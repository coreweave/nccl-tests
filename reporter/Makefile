# Builds the reporter as a static library for nccl-tests builds, plus GPU-free tests.
.RECIPEPREFIX = >
CXX      ?= g++
AR       ?= ar
CXXFLAGS ?= -O2 -g
CXXFLAGS += -std=c++17 -pthread -Wall -Wextra -Wno-unused-parameter -fPIC -Isrc
BUILDDIR ?= build

SRCS := $(wildcard src/*.cc)
OBJS := $(SRCS:src/%.cc=$(BUILDDIR)/%.o)
LIB  := $(BUILDDIR)/libnccltestsext.a

.PHONY: all lib test clean
all: lib
lib: $(LIB)

$(BUILDDIR):
> mkdir -p $@

$(BUILDDIR)/%.o: src/%.cc $(wildcard src/*.h) | $(BUILDDIR)
> $(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB): $(OBJS)
> $(AR) rcs $@ $^

$(BUILDDIR)/foundation_test: test/foundation_test.cc $(LIB)
> $(CXX) $(CXXFLAGS) $< $(LIB) -ldl -pthread -o $@

# Compiles http.cc itself against fake libcurl functions, so it does not link the library.
$(BUILDDIR)/http_setup_test: test/http_setup_test.cc src/http.cc src/http.h | $(BUILDDIR)
> $(CXX) $(CXXFLAGS) $< -ldl -o $@

test: $(BUILDDIR)/foundation_test $(BUILDDIR)/http_setup_test
> BUILDDIR=$(BUILDDIR) bash test/run_tests.sh

clean:
> rm -rf $(BUILDDIR)
