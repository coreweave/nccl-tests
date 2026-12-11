// Versions of the system and of the libraries loaded in this process. Nothing is loaded that
// was not loaded already, and every lookup is optional.
#pragma once
#include "util.h"

namespace ext {

// (name, value) pairs. Names are stable keys such as driver_version or libibverbs.
Pairs collect_library_versions();

}  // namespace ext
