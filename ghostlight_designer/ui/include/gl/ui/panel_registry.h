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

    // Where a panel docks in the default layout: Main (top left), Middle (top,
    // beside Main), Bottom (under both), Right (right column, top) and
    // RightLower (right column, bottom).
    enum class Area { Main, Bottom, Middle, Right, RightLower };

    struct Entry {
        std::string id;
        Factory make;
        Area area = Area::Main;
    };

    void add(std::string id, Factory make, Area area = Area::Main) {
        entries_.push_back({std::move(id), std::move(make), area});
    }
    const std::vector<Entry>& entries() const { return entries_; }

private:
    std::vector<Entry> entries_;
};

}  // namespace gl
