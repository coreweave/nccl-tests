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

test: $(BUILDDIR)/foundation_test
> BUILDDIR=$(BUILDDIR) bash test/run_tests.sh

clean:
> rm -rf $(BUILDDIR)
