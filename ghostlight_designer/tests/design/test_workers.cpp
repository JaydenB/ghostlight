#include <doctest/doctest.h>

#include "gl/design/job_pool.h"
#include "gl/design/latest_worker.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

using namespace std::chrono_literals;

namespace {
// Blocks a worker until released, so tests can queue work behind it.
struct Gate {
    std::mutex m;
    std::condition_variable cv;
    bool open = false;
    void wait() {
        std::unique_lock lock(m);
        cv.wait(lock, [&] { return open; });
    }
    void release() {
        {
            std::lock_guard lock(m);
            open = true;
        }
        cv.notify_all();
    }
};
}  // namespace

TEST_CASE("LatestWorker runs a submitted task") {
    gl::design::LatestWorker worker("test");
    std::atomic<int> ran{0};
    worker.submit([&] { ran = 1; });
    worker.waitIdle();
    CHECK(ran == 1);
}

TEST_CASE("LatestWorker drops waiting work when newer work arrives") {
    gl::design::LatestWorker worker("test");
    Gate gate;
    std::atomic<int> last{0};
    std::atomic<int> count{0};
    worker.submit([&] {
        gate.wait();
        ++count;
    });
    std::this_thread::sleep_for(20ms);  // let the first task start and block
    for (int i = 1; i <= 5; ++i)
        worker.submit([&, i] {
            last = i;
            ++count;
        });
    gate.release();
    worker.waitIdle();
    CHECK(last == 5);
    CHECK(count == 2);  // the blocked task plus only the newest waiting one
}

TEST_CASE("A running task can see newer work waiting and stop early") {
    gl::design::LatestWorker worker("test");
    Gate started, gate;
    std::atomic<bool> sawPending{false};
    worker.submit([&] {
        started.release();
        gate.wait();
        sawPending = worker.cancelled();
    });
    started.wait();
    CHECK_FALSE(worker.cancelled());
    worker.submit([] {});
    CHECK(worker.cancelled());
    gate.release();
    worker.waitIdle();
    CHECK(sawPending);
    CHECK_FALSE(worker.cancelled());
}

TEST_CASE("A running task sees the worker shutting down and can stop early") {
    std::atomic<bool> sawStop{false};
    Gate started;
    {
        gl::design::LatestWorker worker("test");
        worker.submit([&] {
            started.release();
            while (!worker.cancelled()) std::this_thread::yield();
            sawStop = true;
        });
        started.wait();
    }  // the destructor asks the running task to stop, then joins it
    CHECK(sawStop);
}

TEST_CASE("LatestWorker calls notify after each task") {
    std::atomic<int> notified{0};
    gl::design::LatestWorker worker("test", [&] { ++notified; });
    worker.submit([] {});
    worker.waitIdle();
    CHECK(notified == 1);
}

TEST_CASE("ResultSlot keeps only results newer than the last one taken") {
    gl::design::ResultSlot<int> slot;
    slot.put(3, 30);
    slot.put(2, 20);  // older revision than what is waiting: dropped
    auto r = slot.take();
    REQUIRE(r.has_value());
    CHECK(r->revision == 3);
    CHECK(r->value == 30);
    CHECK_FALSE(slot.take().has_value());
    slot.put(1, 10);  // older than what was already shown: dropped
    CHECK_FALSE(slot.take().has_value());
    slot.put(4, 40);
    CHECK(slot.take()->value == 40);
}

TEST_CASE("JobPool keeps one waiting job per key") {
    gl::design::JobPool pool(1);
    Gate gate;
    std::atomic<int> aRuns{0};
    std::atomic<int> lastB{0};
    pool.submit("a", [&] {
        gate.wait();
        ++aRuns;
    });
    std::this_thread::sleep_for(20ms);
    for (int i = 1; i <= 4; ++i) pool.submit("b", [&, i] { lastB = i; });
    pool.submit("a", [&] { ++aRuns; });
    gate.release();
    pool.waitIdle();
    CHECK(aRuns == 2);
    CHECK(lastB == 4);
}

TEST_CASE("JobPool runs different keys in parallel") {
    gl::design::JobPool pool(2);
    Gate gate;
    std::atomic<bool> bRan{false};
    pool.submit("a", [&] { gate.wait(); });
    pool.submit("b", [&] { bRan = true; });
    for (int i = 0; i < 100 && !bRan; ++i) std::this_thread::sleep_for(5ms);
    CHECK(bRan);
    gate.release();
    pool.waitIdle();
}
