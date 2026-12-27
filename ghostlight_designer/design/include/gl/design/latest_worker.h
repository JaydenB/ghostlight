#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>

namespace gl::design {

// One thread with a one-slot inbox: newer work replaces work still waiting.
// Tasks must own copies of everything they read.
class LatestWorker {
public:
    using Task = std::function<void()>;

    // `notify` runs on the worker after each task, e.g. to wake the UI.
    explicit LatestWorker(std::string name, std::function<void()> notify = {})
        : name_(std::move(name)), notify_(std::move(notify)), thread_([this] { loop(); }) {}

    ~LatestWorker() {
        {
            std::lock_guard lock(m_);
            stop_ = true;
            pending_.reset();
        }
        cv_.notify_all();
        thread_.join();
    }

    LatestWorker(const LatestWorker&) = delete;
    LatestWorker& operator=(const LatestWorker&) = delete;

    void submit(Task task) {
        {
            std::lock_guard lock(m_);
            pending_ = std::move(task);
        }
        cv_.notify_all();
    }

    // True while a task runs or waits.
    bool busy() const {
        std::lock_guard lock(m_);
        return running_ || pending_.has_value();
    }

    // True when newer work is waiting or the worker is shutting down. A long
    // task checks this between steps and stops early, since its result would
    // be replaced or thrown away anyway.
    bool cancelled() const {
        std::lock_guard lock(m_);
        return stop_ || pending_.has_value();
    }

    void waitIdle() {
        std::unique_lock lock(m_);
        idle_.wait(lock, [&] { return !running_ && !pending_; });
    }

    const std::string& name() const { return name_; }

private:
    void loop() {
        for (;;) {
            Task task;
            {
                std::unique_lock lock(m_);
                cv_.wait(lock, [&] { return stop_ || pending_.has_value(); });
                if (stop_) return;
                task = std::move(*pending_);
                pending_.reset();
                running_ = true;
            }
            task();
            if (notify_) notify_();
            {
                std::lock_guard lock(m_);
                running_ = false;
            }
            idle_.notify_all();
        }
    }

    std::string name_;
    std::function<void()> notify_;
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::condition_variable idle_;
    std::optional<Task> pending_;
    bool running_ = false;
    bool stop_ = false;
    std::thread thread_;  // last: starts after everything above exists
};

// Hand-off from a worker to the UI. Keeps the newest result, and drops any
// result older than the newest one already put or taken.
template <class T>
class ResultSlot {
public:
    struct Result {
        std::uint64_t revision;
        T value;
    };

    void put(std::uint64_t revision, T value) {
        std::lock_guard lock(m_);
        if (revision < floor_) return;
        if (waiting_ && waiting_->revision > revision) return;
        waiting_ = Result{revision, std::move(value)};
    }

    std::optional<Result> take() {
        std::lock_guard lock(m_);
        if (!waiting_) return std::nullopt;
        floor_ = waiting_->revision;
        return std::exchange(waiting_, std::nullopt);
    }

private:
    std::mutex m_;
    std::optional<Result> waiting_;
    std::uint64_t floor_ = 0;
};

}  // namespace gl::design
