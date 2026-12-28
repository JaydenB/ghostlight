#pragma once

#include "ghostlight/settings/registry.h"

#include <utility>
#include <vector>

namespace ghostlight::settings::detail {

// Every setting's id and its field.
const std::vector<std::pair<const char*, Ref>>& bindings();

}  // namespace ghostlight::settings::detail
