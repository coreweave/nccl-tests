# syntax=docker/dockerfile:1.7

ARG CUDA_VERSION=13.5.0
ARG BASE_IMAGE=nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04
FROM ${BASE_IMAGE} AS base

ENV NV_CUDNN_VERSION='9.28.1.4-1'
ENV NV_CUDNN_PACKAGE_NAME="libcudnn9-cuda-${CUDA_VERSION%%.*}"
ENV NV_CUDNN_PACKAGE="libcudnn9-cuda-${CUDA_VERSION%%.*}=${NV_CUDNN_VERSION}"
ENV NV_CUDNN_PACKAGE_DEV="libcudnn9-dev-cuda-${CUDA_VERSION%%.*}=${NV_CUDNN_VERSION}"
ARG NV_CUDNN_PACKAGE_HEADERS="libcudnn9-headers-cuda-${CUDA_VERSION%%.*}=${NV_CUDNN_VERSION}"

LABEL com.nvidia.cudnn.version="${NV_CUDNN_VERSION}"

RUN apt-get -qq update && \
    apt-get -qq install -y \
        --no-install-recommends \
        "${NV_CUDNN_PACKAGE}" \
        "${NV_CUDNN_PACKAGE_DEV}" \
        "${NV_CUDNN_PACKAGE_HEADERS}" && \
    apt-mark hold "${NV_CUDNN_PACKAGE_NAME}" && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

ARG DEBIAN_FRONTEND=noninteractive
RUN echo 'Howdy :D'
RUN apt-get -qq update && \
    apt-get -qq install -y \
        --allow-change-held-packages \
        --no-install-recommends \
        --allow-downgrades \
        build-essential libtool autoconf automake autotools-dev unzip \
        ca-certificates \
        wget curl openssh-server vim environment-modules \
        iputils-ping net-tools \
        libnuma1 libsubunit0 libpci-dev \
        libpmix-dev \
        "datacenter-gpu-manager-4-cuda${CUDA_VERSION%%.*}" \
        "datacenter-gpu-manager-4-proprietary-cuda${CUDA_VERSION%%.*}" \
        datacenter-gpu-manager-4-proprietary \
        pci.ids usb.ids \
        git && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# DOCA-OFED userspace (RDMA verbs stack)
# libmlx5 must come from DOCA-OFED, not inbox rdma-core: HPC-X and the NCCL
# SHARP/RDMA plugin import MLX5_1.25 provider symbols that inbox lacks.
ARG TARGETARCH
ARG DOCA_OFED_VERSION=3.4.0
RUN . /etc/os-release && \
    case "${TARGETARCH}" in \
      amd64) DOCA_ARCH=x86_64 ;; \
      arm64) DOCA_ARCH=arm64-sbsa ;; \
      *) echo "unsupported TARGETARCH '${TARGETARCH}' for DOCA-OFED" >&2; exit 1 ;; \
    esac && \
    DOCA_REPO="linux.mellanox.com/public/repo/doca/${DOCA_OFED_VERSION:?}/ubuntu${VERSION_ID:?}/${DOCA_ARCH}" && \
    wget -qO /usr/share/keyrings/doca_keyring.gpg "https://${DOCA_REPO}/doca_keyring.gpg" && \
    # apt reaches this repository over HTTP rather than HTTPS because linux.mellanox.com
    # closes TLS connections without a close_notify frame, which OpenSSL on Ubuntu
    # 26.04 treats as a truncated transfer. signed-by keeps the contents verified.
    echo "deb [signed-by=/usr/share/keyrings/doca_keyring.gpg] http://${DOCA_REPO} /" \
      > /etc/apt/sources.list.d/doca.list

RUN apt-get -qq update \
    && apt-get -qq install -y --no-install-recommends \
    ibverbs-utils libibverbs-dev libibumad3 libibumad-dev librdmacm-dev rdmacm-utils infiniband-diags ibverbs-providers \
    && rm -rf /var/lib/apt/lists/*


FROM base AS builder-base
RUN apt-get -qq update && \
    apt-get -qq install -y --no-install-recommends \
      build-essential devscripts debhelper fakeroot pkg-config check && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*


FROM builder-base AS libnccl2
# NCCL
ARG TARGET_NCCL_VERSION='2.32.7-1'
ARG CUDA_ARCH_LIST='80 89 90 100 120'
# Converts CUDA_ARCH_LIST to '-gencode=arch=compute_XX,code=sm_XX -gencode=...' format with PTX for the last listed arch
RUN case "${CUDA_VERSION}" in 12.[0-7].*) \
      CUDA_ARCH_LIST="${CUDA_ARCH_LIST% 100 120}" ;; \
    esac && \
    NVCC_GENCODE="$( \
    echo "${CUDA_ARCH_LIST}" | sed -e \
      's:\S\+:-gencode=arch=compute_\0,code=sm_\0:g; s:_[[:digit:]]\+$:\0 -gencode=arch=compute\0,code=compute\0:' \
    )" && \
    BUILD_THREADS="$(echo "${NVCC_GENCODE}" | wc -w)" && \
    mkdir /tmp/build && \
    cd /tmp/build && \
    wget -qO- "https://github.com/NVIDIA/nccl/archive/refs/tags/v${TARGET_NCCL_VERSION}.tar.gz" \
    | tar --strip-components=1 -xzf - && \
    sed -i -E \
      's@^\t(\$\(NVCC\) .* -dlink )@\tNVCC_APPEND_FLAGS="$$(printf "%s" "$$NVCC_APPEND_FLAGS" | sed -E "s/(^|[[:space:]])(--threads|-t)(=|[[:space:]]*)[0-9]+//g") --threads=1" \1@' \
      src/device/Makefile src/diagnostics/device/Makefile && \
    grep -q -- '--threads=1' src/device/Makefile && \
    grep -q -- '--threads=1' src/diagnostics/device/Makefile && \
    NVCC_APPEND_FLAGS="--threads=${BUILD_THREADS}" \
      make -j20 pkg.debian.build NVCC_GENCODE="${NVCC_GENCODE}" && \
    cd build/pkg/deb && \
    ls -l && \
    mkdir /tmp/libnccl2 && \
    mv ./libnccl*.deb /tmp/libnccl2/ && \
    cd /tmp && \
    rm -r /tmp/build


FROM builder-base AS gdrcopy
# GDRCopy userspace components (2.4)
RUN mkdir /tmp/build /tmp/gdrcopy && \
    cd /tmp/build && \
    wget -qO- 'https://github.com/NVIDIA/gdrcopy/archive/refs/tags/v2.4.tar.gz' | tar xzf - && \
    CUDA=/usr/local/cuda ./gdrcopy-2.4/packages/build-deb-packages.sh -k && \
    mv ./gdrcopy-tests_2.4*.deb ./libgdrapi_2.4*.deb /tmp/gdrcopy/ && \
    cd /tmp && \
    rm -r /tmp/build


FROM builder-base AS perftest
# IB perftest with GDR
ENV PERFTEST_VERSION_HASH=5b47ede
RUN mkdir /tmp/build && \
    cd /tmp/build && \
    git clone https://github.com/coreweave/perftest && \
    cd perftest && \
    git checkout $PERFTEST_VERSION_HASH && \
    if [ "${CUDA_VERSION%%.*}" -ge 13 ]; then \
      sed -Eie 's@cuCtxCreate\(([^),]+),([^),]+),([^),]+)\)@cuCtxCreate(\1, NULL,\2,\3)@' src/cuda_memory.c; \
    fi && \
    ./autogen.sh && \
    ./configure CUDA_H_PATH=/usr/local/cuda/include/cuda.h && \
    make -j20 && \
    mkdir /tmp/perftest && \
    make install DESTDIR=/tmp/perftest && \
    cd /tmp && \
    rm -r /tmp/build


FROM builder-base AS nvbandwidth
ARG NVBANDWIDTH_VERSION='0.8'
ARG CUDA_ARCH_LIST='80;89;90;100;120'
RUN case "${CUDA_VERSION}" in 12.[0-7].*) \
      CUDA_ARCH_LIST="${CUDA_ARCH_LIST%;100*}"; \
    esac && \
    mkdir /tmp/build && \
    cd /tmp/build && \
    apt-get -qq update && \
    apt-get -qq install --no-install-recommends -y \
      libboost-program-options-dev cmake && \
    apt-get clean && \
    wget -qO- "https://github.com/NVIDIA/nvbandwidth/archive/refs/tags/v${NVBANDWIDTH_VERSION}.tar.gz" \
    | tar --strip-components=1 -xzf - && \
    cmake -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH_LIST}" . && \
    make -j20 && \
    mkdir -p /tmp/nvbandwidth/usr/bin && \
    install nvbandwidth /tmp/nvbandwidth/usr/bin/ && \
    cd /tmp && \
    rm -r /tmp/build


FROM builder-base AS hpcx
# HPC-X
# grep + sed is used as a workaround to update hardcoded pkg-config / libtools archive / CMake prefixes
ARG HPCX_DISTRIBUTION="hpcx-v2.51-gcc-doca_ofed-ubuntu24.04-cuda13"
RUN cd /tmp && \
    DIST_NAME="${HPCX_DISTRIBUTION}-$(uname -m)" && \
    HPCX_DIR="/opt/hpcx" && \
    wget -q -O - "https://ml-dev.cwobject.com/ci/nccl-tests/${DIST_NAME}.tbz" | tar --no-same-owner -xjf - && \
    grep -IrlF "/build-result/${DIST_NAME}" "${DIST_NAME}" | xargs -rd'\n' sed -i -e "s:/build-result/${DIST_NAME}:${HPCX_DIR}:g" && \
    mv "${DIST_NAME}" "${HPCX_DIR}" && \
    rm -f /opt/hpcx/ompi && \
    rm -rf /opt/hpcx/ompi4 /opt/hpcx/ompi5 && \
    sed -i 's:{HPCX_DIR}/ompi[45]:{HPCX_DIR}/ompi:g' /opt/hpcx/hpcx-init.sh

# Rebuild OpenMPI to support SLURM
SHELL ["/bin/bash", "-c"]
RUN source /opt/hpcx/hpcx-init.sh && \
    hpcx_load && \
    cd /opt/hpcx/sources && \
    tar -xzf openmpi4-gitclone.tar.gz && \
    cd openmpi-gitclone && \
    ./configure -C --prefix=/opt/hpcx/ompi \
      --with-hcoll=/opt/hpcx/hcoll --with-ucx=/opt/hpcx/ucx \
      --with-platform=contrib/platform/mellanox/optimized \
      --with-slurm --with-hwloc --with-libevent \
      --with-pmix="/usr/lib/$(gcc -print-multiarch)/pmix2" \
      --without-xpmem --with-cuda --with-ucc=/opt/hpcx/ucc && \
      make -j20 && \
      make -j20 install && \
      cd .. && \
      rm -r openmpi-gitclone
SHELL ["/bin/sh", "-c"]


FROM base
RUN --mount=type=bind,from=libnccl2,source=/tmp/libnccl2,target=/tmp/install \
    cd /tmp/install && dpkg -i *.deb
RUN --mount=type=bind,from=gdrcopy,source=/tmp/gdrcopy,target=/tmp/install \
    cd /tmp/install && dpkg -i *.deb

COPY --link --from=perftest /tmp/perftest/ /
COPY --link --from=nvbandwidth /tmp/nvbandwidth/ /
COPY --link --from=hpcx /opt/hpcx /opt/hpcx

RUN ldconfig

# HPC-X Environment variables
COPY ./printpaths.sh /tmp
SHELL ["/bin/bash", "-c"]
RUN source /opt/hpcx/hpcx-init.sh && \
    hpcx_load && \
    # Uncomment to stop a run early with the ENV definitions for the below section
    # /tmp/printpaths.sh ENV && false && \
    # Preserve environment variables in new login shells \
    alias install='install --owner=0 --group=0' && \
    /tmp/printpaths.sh export \
      | install --mode=644 /dev/stdin /etc/profile.d/hpcx-env.sh && \
    # Preserve environment variables (except *PATH*) when sudoing
    install -d --mode=0755 /etc/sudoers.d && \
    /tmp/printpaths.sh \
      | sed -E -e '{ \
          # Convert NAME=value to just NAME \
          s:^([^=]+)=.*$:\1:g ; \
          # Filter out any variables with PATH in their names \
          /PATH/d ; \
          # Format them into /etc/sudoers env_keep directives \
          s:^.*$:Defaults env_keep += "\0":g \
        }' \
      | install --mode=440 /dev/stdin /etc/sudoers.d/hpcx-env && \
    # Register shared libraries with ld regardless of LD_LIBRARY_PATH
    echo $LD_LIBRARY_PATH | tr ':' '\n' \
      | install --mode=644 /dev/stdin /etc/ld.so.conf.d/hpcx.conf && \
    rm /tmp/printpaths.sh
SHELL ["/bin/sh", "-c"]

# The following envs are from the output of the printpaths ENV script.
# Uncomment "/tmp/printpaths.sh ENV" above to run the script
# as part of a Docker build. Copy-paste the updated output in here.
# These ENVs need to be updated on new HPC-X install, different base image
# or any path related modifications before this stage in the Dockerfile.

# Begin auto-generated paths
ENV HPCX_DIR=/opt/hpcx
ENV HPCX_UCX_DIR=/opt/hpcx/ucx
ENV HPCX_UCC_DIR=/opt/hpcx/ucc
ENV HPCX_SHARP_DIR=/opt/hpcx/sharp
ENV HPCX_NCCL_RDMA_SHARP_PLUGIN_DIR=/opt/hpcx/nccl_rdma_sharp_plugin
ENV HPCX_HCOLL_DIR=/opt/hpcx/hcoll
ENV HPCX_MPI_DIR=/opt/hpcx/ompi
ENV HPCX_OSHMEM_DIR=/opt/hpcx/ompi
ENV HPCX_MPI_TESTS_DIR=/opt/hpcx/ompi/tests
ENV HPCX_OSU_DIR=/opt/hpcx/ompi/tests/osu-micro-benchmarks
ENV HPCX_OSU_CUDA_DIR=/opt/hpcx/ompi/tests/osu-micro-benchmarks-cuda
ENV HPCX_IPM_DIR=""
ENV HPCX_CLUSTERKIT_DIR=/opt/hpcx/clusterkit
ENV OMPI_HOME=/opt/hpcx/ompi
ENV MPI_HOME=/opt/hpcx/ompi
ENV OSHMEM_HOME=/opt/hpcx/ompi
ENV OPAL_PREFIX=/opt/hpcx/ompi
ENV OLD_PATH=/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV PATH=/opt/hpcx/sharp/bin:/opt/hpcx/clusterkit/bin:/opt/hpcx/hcoll/bin:/opt/hpcx/ucc/bin:/opt/hpcx/ucx/bin:/opt/hpcx/ompi/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV OLD_LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64
ENV LD_LIBRARY_PATH=/opt/hpcx/nccl_spectrum-x_plugin/lib:/opt/hpcx/nccl_rdma_sharp_plugin/lib:/opt/hpcx/ucc/lib/ucc:/opt/hpcx/ucc/lib:/opt/hpcx/ucx/lib/ucx:/opt/hpcx/ucx/lib:/opt/hpcx/sharp/lib:/opt/hpcx/hcoll/lib:/opt/hpcx/ompi/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64
ENV OLD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs
ENV LIBRARY_PATH=/opt/hpcx/nccl_spectrum-x_plugin/lib:/opt/hpcx/nccl_rdma_sharp_plugin/lib:/opt/hpcx/sharp/lib:/opt/hpcx/ucc/lib:/opt/hpcx/ucx/lib:/opt/hpcx/hcoll/lib:/opt/hpcx/ompi/lib:/usr/local/cuda/lib64/stubs
ENV OLD_CPATH=""
ENV CPATH=/opt/hpcx/ompi/include:/opt/hpcx/ucc/include:/opt/hpcx/ucx/include:/opt/hpcx/sharp/include:/opt/hpcx/hcoll/include
ENV PKG_CONFIG_PATH=/opt/hpcx/hcoll/lib/pkgconfig:/opt/hpcx/sharp/lib/pkgconfig:/opt/hpcx/ucx/lib/pkgconfig:/opt/hpcx/ompi/lib/pkgconfig
# End of auto-generated paths

# Disable UCX VFS to stop errors about fuse mount failure
ENV UCX_VFS_ENABLE=no

# NCCL SHARP Plugin (master)
### Disabled as HPC-X has a recent enough version at this time
# RUN cd /tmp && \
#     wget -q https://github.com/Mellanox/nccl-rdma-sharp-plugins/archive/refs/heads/master.zip && \
#     unzip master.zip && \
#     cd nccl-rdma-sharp-plugins-master && \
#     ./autogen.sh && \
#     ./configure --with-cuda=/usr/local/cuda-${CUDA_VERSION_MAJOR} --prefix=/usr && \
#     make && \
#     make install && \
#     rm /opt/hpcx/nccl_rdma_sharp_plugin/lib/* && \
#     rm -r /tmp/*

# NCCL Tests, built from the CoreWeave fork with the result reporter in ./reporter.
# The reporter stays off unless NCCL_TESTS_REPORT_URL or NCCL_TESTS_REPORT=1 is set, or one
# of the REPORTER_DEFAULT_HOSTS resolves inside a cluster. Both lists are empty by default.
# NCCL_TESTS_REPORT=0 turns it off. Log files are uploaded only with NCCL_TESTS_REPORT_LOGS=1,
# to REPORTER_ARTIFACT_HOSTS, also empty by default. See reporter/README.md.
ARG REPORTER_DEFAULT_HOSTS=""
ARG REPORTER_SKIP_NAMESPACES=""
ARG REPORTER_ARTIFACT_HOSTS=""
# The build passes the image reference in, and the reporter records it with every report.
ARG REPORTER_IMAGE=""
ENV NCCL_TESTS_REPORT_IMAGE=${REPORTER_IMAGE}
ENV NCCL_TESTS_REPO=coreweave/nccl-tests-json
ENV NCCL_TESTS_COMMITISH=2db7a4588328fd8deb36af4c79cfef2dad2456f2
COPY reporter /opt/nccl-tests-reporter
RUN make -C /opt/nccl-tests-reporter clean lib \
        DEFAULT_HOSTS="${REPORTER_DEFAULT_HOSTS}" \
        SKIP_NAMESPACES="${REPORTER_SKIP_NAMESPACES}" \
        ARTIFACT_HOSTS="${REPORTER_ARTIFACT_HOSTS}"
WORKDIR /opt/nccl-tests
RUN wget -q -O - https://github.com/${NCCL_TESTS_REPO}/archive/${NCCL_TESTS_COMMITISH}.tar.gz | tar --strip-components=1 -xzf - && \
    make -j20 MPI=1 EXT_DIR=/opt/nccl-tests-reporter && \
    ln -s /opt/nccl-tests /opt/nccl_tests

ADD run_test.py /opt/nccl-tests/run_test.py
ADD wait_for_workers.py /opt/nccl-tests/wait_for_workers.py
RUN chmod 755 /opt/nccl-tests/run_test.py /opt/nccl-tests/wait_for_workers.py

RUN ldconfig

# SSH dependencies for MPI
RUN sed -i 's/[ #]\(.*StrictHostKeyChecking \).*/ \1no/g' /etc/ssh/ssh_config && \
    echo "    UserKnownHostsFile /dev/null" >> /etc/ssh/ssh_config && \
    sed -i 's/#\(StrictModes \).*/\1no/g' /etc/ssh/sshd_config && \
    mkdir /var/run/sshd -p
