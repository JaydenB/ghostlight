#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace gl::design {

// The analysis pool. Each key (one per panel) has at most one job waiting and
// one running; a newer job for the same key replaces the waiting one.
class JobPool {
public:
    using Task = std::function<void()>;

    explicit JobPool(unsigned threads, std::function<void()> notify = {});
    ~JobPool();
    JobPool(const JobPool&) = delete;
    JobPool& operator=(const JobPool&) = delete;

    void submit(const std::string& key, Task task);
    void waitIdle();
    bool idle();

private:
    void loop();

    std::function<void()> notify_;
    std::mutex m_;
    std::condition_variable cv_;
    std::condition_variable idle_;
    std::map<std::string, Task> pending_;
    std::deque<std::string> order_;  // keys with pending work, oldest first
    std::set<std::string> running_;
    bool stop_ = false;
    std::vector<std::thread> threads_;
};

}  // namespace gl::design
