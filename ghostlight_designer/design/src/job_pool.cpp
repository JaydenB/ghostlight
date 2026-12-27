#include "gl/design/job_pool.h"

#include <algorithm>

namespace gl::design {

JobPool::JobPool(unsigned threads, std::function<void()> notify) : notify_(std::move(notify)) {
    threads = std::max(1u, threads);
    for (unsigned i = 0; i < threads; ++i) threads_.emplace_back([this] { loop(); });
}

JobPool::~JobPool() {
    {
        std::lock_guard lock(m_);
        stop_ = true;
        pending_.clear();
        order_.clear();
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
}

void JobPool::submit(const std::string& key, Task task) {
    {
        std::lock_guard lock(m_);
        if (pending_.find(key) == pending_.end()) order_.push_back(key);
        pending_[key] = std::move(task);
    }
    cv_.notify_all();
}

void JobPool::waitIdle() {
    std::unique_lock lock(m_);
    idle_.wait(lock, [&] { return pending_.empty() && running_.empty(); });
}

bool JobPool::idle() {
    std::lock_guard lock(m_);
    return pending_.empty() && running_.empty();
}

void JobPool::loop() {
    for (;;) {
        std::string key;
        Task task;
        {
            std::unique_lock lock(m_);
            // Take the oldest key that isn't already running on another thread.
            auto runnable = [&] {
                return std::find_if(order_.begin(), order_.end(),
                                    [&](const std::string& k) { return !running_.count(k); });
            };
            cv_.wait(lock, [&] { return stop_ || runnable() != order_.end(); });
            if (stop_) return;
            auto it = runnable();
            key = *it;
            order_.erase(it);
            task = std::move(pending_[key]);
            pending_.erase(key);
            running_.insert(key);
        }
        task();
        if (notify_) notify_();
        {
            std::lock_guard lock(m_);
            running_.erase(key);
        }
        cv_.notify_all();  // a waiting job for this key may now run
        idle_.notify_all();
    }
}

}  // namespace gl::design
