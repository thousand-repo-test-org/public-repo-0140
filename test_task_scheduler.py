"""Tests for task_scheduler module.

Covers TaskScheduler, Task, TaskState, RetryPolicy, dependency tracking,
cycle detection, priority ordering, cascade cancellation, and callbacks.
"""

import time
import pytest
from task_scheduler import (
    Task,
    TaskState,
    TaskPriority,
    TaskResult,
    TaskScheduler,
    RetryPolicy,
    CyclicDependencyError,
    TaskNotFoundError,
    DuplicateTaskError,
)


class TestRetryPolicy:
    """Retry behavior configuration."""

    def test_no_retry_by_default(self):
        p = RetryPolicy()
        assert not p.should_retry(TaskState.FAILED, 0)

    def test_retries_up_to_max(self):
        p = RetryPolicy(max_retries=3)
        assert p.should_retry(TaskState.FAILED, 0)
        assert p.should_retry(TaskState.FAILED, 2)
        assert not p.should_retry(TaskState.FAILED, 3)

    def test_no_retry_on_timeout_by_default(self):
        p = RetryPolicy(max_retries=3)
        assert not p.should_retry(TaskState.TIMED_OUT, 0)

    def test_retry_on_timeout_when_enabled(self):
        p = RetryPolicy(max_retries=3, retry_on_timeout=True)
        assert p.should_retry(TaskState.TIMED_OUT, 0)

    def test_exponential_backoff_delay(self):
        p = RetryPolicy(base_delay_seconds=1.0, exponential_backoff=True)
        assert p.delay_for_attempt(0) == 1.0
        assert p.delay_for_attempt(1) == 2.0
        assert p.delay_for_attempt(2) == 4.0

    def test_delay_capped_at_max(self):
        p = RetryPolicy(
            base_delay_seconds=1.0,
            max_delay_seconds=5.0,
            exponential_backoff=True,
        )
        assert p.delay_for_attempt(10) == 5.0

    def test_constant_delay_without_backoff(self):
        p = RetryPolicy(base_delay_seconds=2.0, exponential_backoff=False)
        assert p.delay_for_attempt(0) == 2.0
        assert p.delay_for_attempt(5) == 2.0


class TestTaskPriority:
    """Priority comparison."""

    def test_ordering(self):
        assert TaskPriority.LOW < TaskPriority.NORMAL
        assert TaskPriority.NORMAL < TaskPriority.HIGH
        assert TaskPriority.HIGH < TaskPriority.CRITICAL


class TestTaskSchedulerBasic:
    """Core scheduler operations."""

    def test_add_and_get_task(self):
        s = TaskScheduler()
        t = Task(id="t1", name="test task")
        s.add_task(t)
        assert s.get_task("t1").name == "test task"

    def test_duplicate_task_raises(self):
        s = TaskScheduler()
        s.add_task(Task(id="t1"))
        with pytest.raises(DuplicateTaskError):
            s.add_task(Task(id="t1"))

    def test_get_missing_task_raises(self):
        s = TaskScheduler()
        with pytest.raises(TaskNotFoundError):
            s.get_task("nonexistent")

    def test_task_count(self):
        s = TaskScheduler()
        s.add_task(Task(id="a"))
        s.add_task(Task(id="b"))
        assert s.task_count == 2

    def test_invalid_max_concurrent(self):
        with pytest.raises(ValueError, match="positive"):
            TaskScheduler(max_concurrent=0)


class TestTaskExecution:
    """Running tasks and collecting results."""

    def test_run_single_task(self):
        s = TaskScheduler()
        s.add_task(Task(id="t1", fn=lambda: 42))
        results = s.run_all()
        assert len(results) == 1
        assert results[0].state == TaskState.COMPLETED
        assert results[0].value == 42

    def test_run_task_without_fn(self):
        s = TaskScheduler()
        s.add_task(Task(id="noop"))
        results = s.run_all()
        assert results[0].state == TaskState.COMPLETED

    def test_failed_task(self):
        def failing():
            raise RuntimeError("boom")

        s = TaskScheduler()
        s.add_task(Task(id="bad", fn=failing))
        results = s.run_all()
        assert results[0].state == TaskState.FAILED
        assert "boom" in results[0].error

    def test_duration_tracked(self):
        def slow():
            time.sleep(0.01)
            return "done"

        s = TaskScheduler()
        s.add_task(Task(id="slow", fn=slow))
        results = s.run_all()
        assert results[0].duration_seconds >= 0.01

    def test_cancel_pending_task(self):
        s = TaskScheduler()
        s.add_task(Task(id="t1", fn=lambda: 1))
        assert s.cancel_task("t1") is True
        assert s.get_task("t1").state == TaskState.CANCELLED
        results = s.run_all()
        assert len(results) == 0  # cancelled task not run

    def test_cancel_nonexistent_raises(self):
        s = TaskScheduler()
        with pytest.raises(TaskNotFoundError):
            s.cancel_task("nope")


class TestTaskDependencies:
    """Dependency tracking and ordering."""

    def test_dependency_ordering(self):
        execution_order = []
        s = TaskScheduler()
        s.add_task(Task(id="a", fn=lambda: execution_order.append("a")))
        s.add_task(Task(id="b", fn=lambda: execution_order.append("b")))
        s.add_dependency("b", "a")  # b depends on a
        s.run_all()
        assert execution_order == ["a", "b"]

    def test_diamond_dependency(self):
        order = []
        s = TaskScheduler()
        s.add_task(Task(id="root", fn=lambda: order.append("root")))
        s.add_task(Task(id="left", fn=lambda: order.append("left")))
        s.add_task(Task(id="right", fn=lambda: order.append("right")))
        s.add_task(Task(id="leaf", fn=lambda: order.append("leaf")))
        s.add_dependency("left", "root")
        s.add_dependency("right", "root")
        s.add_dependency("leaf", "left")
        s.add_dependency("leaf", "right")
        s.run_all()
        assert order[0] == "root"
        assert order[-1] == "leaf"
        assert set(order[1:3]) == {"left", "right"}

    def test_self_dependency_raises(self):
        s = TaskScheduler()
        s.add_task(Task(id="a"))
        with pytest.raises(CyclicDependencyError):
            s.add_dependency("a", "a")

    def test_cyclic_dependency_raises(self):
        s = TaskScheduler()
        s.add_task(Task(id="a"))
        s.add_task(Task(id="b"))
        s.add_dependency("b", "a")
        with pytest.raises(CyclicDependencyError):
            s.add_dependency("a", "b")

    def test_dependency_on_nonexistent_raises(self):
        s = TaskScheduler()
        s.add_task(Task(id="a"))
        with pytest.raises(TaskNotFoundError):
            s.add_dependency("a", "ghost")

    def test_cascade_cancel_on_failure(self):
        def fail():
            raise RuntimeError("oops")

        s = TaskScheduler()
        s.add_task(Task(id="root", fn=fail))
        s.add_task(Task(id="child", fn=lambda: "ok"))
        s.add_dependency("child", "root")
        s.run_all()
        assert s.get_task("root").state == TaskState.FAILED
        assert s.get_task("child").state == TaskState.CANCELLED


class TestTaskPriorityOrdering:
    """Priority-based scheduling within dependency tiers."""

    def test_higher_priority_runs_first(self):
        order = []
        s = TaskScheduler(max_concurrent=1)
        s.add_task(Task(id="low", fn=lambda: order.append("low"), priority=TaskPriority.LOW))
        s.add_task(Task(id="high", fn=lambda: order.append("high"), priority=TaskPriority.HIGH))
        s.add_task(Task(id="normal", fn=lambda: order.append("normal"), priority=TaskPriority.NORMAL))
        s.run_all()
        assert order == ["high", "normal", "low"]


class TestTaskCallbacks:
    """Completion and failure callbacks."""

    def test_on_complete_callback(self):
        completed = []
        s = TaskScheduler()
        s.on_complete(lambda r: completed.append(r.task_id))
        s.add_task(Task(id="t1", fn=lambda: 1))
        s.run_all()
        assert completed == ["t1"]

    def test_on_fail_callback(self):
        failed = []
        s = TaskScheduler()
        s.on_fail(lambda r: failed.append(r.task_id))
        s.add_task(Task(id="bad", fn=lambda: (_ for _ in ()).throw(RuntimeError("x"))))
        s.run_all()
        assert failed == ["bad"]


class TestTaskRetry:
    """Retry policy integration with scheduler."""

    def test_retries_on_failure(self):
        attempts = []

        def flaky():
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError("not yet")
            return "success"

        policy = RetryPolicy(max_retries=3, base_delay_seconds=0.001)
        s = TaskScheduler()
        s.add_task(Task(id="flaky", fn=flaky, retry_policy=policy))
        results = s.run_all()
        assert results[0].state == TaskState.COMPLETED
        assert results[0].attempts == 3


class TestTaskTags:
    """Tag-based task filtering."""

    def test_tasks_by_tag(self):
        s = TaskScheduler()
        s.add_task(Task(id="a", tags={"deploy", "fast"}))
        s.add_task(Task(id="b", tags={"test"}))
        s.add_task(Task(id="c", tags={"deploy"}))
        deploy_tasks = s.tasks_by_tag("deploy")
        assert sorted(t.id for t in deploy_tasks) == ["a", "c"]

    def test_no_matching_tags(self):
        s = TaskScheduler()
        s.add_task(Task(id="a", tags={"x"}))
        assert s.tasks_by_tag("y") == []


class TestTaskSummary:
    """Summary and execution order inspection."""

    def test_summary(self):
        s = TaskScheduler()
        s.add_task(Task(id="a", fn=lambda: 1))
        s.add_task(Task(id="b", fn=lambda: (_ for _ in ()).throw(RuntimeError("x"))))
        s.run_all()
        summary = s.summary()
        assert summary.get("COMPLETED", 0) >= 1
        assert summary.get("FAILED", 0) >= 1

    def test_execution_order(self):
        s = TaskScheduler()
        s.add_task(Task(id="a"))
        s.add_task(Task(id="b"))
        s.add_task(Task(id="c"))
        s.add_dependency("b", "a")
        s.add_dependency("c", "b")
        order = s.get_execution_order()
        assert order == ["a", "b", "c"]
