#pragma once

#include "gl/ui/panel.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace gl {

// Every built-in panel registers a factory here, from panels/register.cpp.
class PanelRegistry {
public:
    using Factory = std::function<std::unique_ptr<Panel>()>;

    struct Entry {
        std::string id;
        Factory make;
    };

    void add(std::string id, Factory make) { entries_.push_back({std::move(id), std::move(make)}); }
    const std::vector<Entry>& entries() const { return entries_; }

private:
    std::vector<Entry> entries_;
};

}  // namespace gl
