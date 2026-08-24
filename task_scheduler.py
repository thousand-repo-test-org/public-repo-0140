"""Priority-based task scheduler with dependency tracking and execution control.

Provides a DAG-based task execution engine that respects dependencies,
priority ordering, concurrency limits, timeout enforcement, and retry
policies. Designed for offline batch processing, not real-time scheduling.
"""

from __future__ import annotations

import time
import uuid
import logging
from typing import Callable, Any, TypeVar, Generic
from dataclasses import dataclass, field
from enum import Enum, auto
from collections import defaultdict

T = TypeVar("T")
logger = logging.getLogger(__name__)


class TaskState(Enum):
    """Lifecycle states of a scheduled task."""
    PENDING = auto()
    READY = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()
    CANCELLED = auto()
    TIMED_OUT = auto()


class TaskPriority(Enum):
    """Scheduling priority — higher values run first."""
    LOW = 0
    NORMAL = 50
    HIGH = 100
    CRITICAL = 200

    def __lt__(self, other: "TaskPriority") -> bool:
        return self.value < other.value


@dataclass
class RetryPolicy:
    """Configurable retry behavior for failed tasks."""
    max_retries: int = 0
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 60.0
    exponential_backoff: bool = True
    retry_on_timeout: bool = False

    def delay_for_attempt(self, attempt: int) -> float:
        """Compute the delay before retry attempt N (0-indexed)."""
        if not self.exponential_backoff:
            return self.base_delay_seconds
        delay = self.base_delay_seconds * (2 ** attempt)
        return min(delay, self.max_delay_seconds)

    def should_retry(self, state: TaskState, attempt: int) -> bool:
        """Whether a retry is warranted given the current state and attempt count."""
        if attempt >= self.max_retries:
            return False
        if state == TaskState.FAILED:
            return True
        if state == TaskState.TIMED_OUT and self.retry_on_timeout:
            return True
        return False


@dataclass
class TaskResult:
    """Outcome of a task execution."""
    task_id: str
    state: TaskState
    value: Any = None
    error: str | None = None
    duration_seconds: float = 0.0
    attempts: int = 1


@dataclass
class Task:
    """A unit of work in the scheduler.

    Tasks have an identity, a callable to execute, an optional timeout,
    a priority level, and may declare dependencies on other tasks.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    fn: Callable[[], Any] | None = None
    priority: TaskPriority = TaskPriority.NORMAL
    timeout_seconds: float = 0.0
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    tags: set[str] = field(default_factory=set)
    metadata: dict[str, Any] = field(default_factory=dict)

    # Internal state
    state: TaskState = TaskState.PENDING
    dependencies: set[str] = field(default_factory=set)
    result: TaskResult | None = None
    _attempt: int = 0
    _created_at: float = field(default_factory=time.monotonic)

    def __post_init__(self):
        if not self.name:
            self.name = self.id


class CyclicDependencyError(Exception):
    """Raised when task dependencies form a cycle."""
    pass


class TaskNotFoundError(Exception):
    """Raised when referencing a task that doesn't exist."""
    pass


class DuplicateTaskError(Exception):
    """Raised when adding a task with an ID that already exists."""
    pass


class TaskScheduler:
    """DAG-based task scheduler with priority ordering and dependency tracking.

    Tasks are organized in a directed acyclic graph where edges represent
    "must complete before" relationships. The scheduler processes tasks
    in topological order, respecting priority within each dependency tier.

    This is a synchronous, single-threaded scheduler — it does not spawn
    threads or processes. Concurrency limits control how many tasks are
    logically "active" at once (useful for simulation or resource tracking).
    """

    def __init__(self, max_concurrent: int = 1) -> None:
        if max_concurrent <= 0:
            raise ValueError(f"max_concurrent must be positive, got {max_concurrent}")
        self._max_concurrent = max_concurrent
        self._tasks: dict[str, Task] = {}
        self._dependents: dict[str, set[str]] = defaultdict(set)
        self._on_complete: list[Callable[[TaskResult], None]] = []
        self._on_fail: list[Callable[[TaskResult], None]] = []

    def add_task(self, task: Task) -> str:
        """Register a task with the scheduler. Returns the task ID."""
        if task.id in self._tasks:
            raise DuplicateTaskError(f"Task {task.id!r} already exists")
        self._tasks[task.id] = task
        return task.id

    def add_dependency(self, task_id: str, depends_on: str) -> None:
        """Declare that task_id cannot start until depends_on completes."""
        if task_id not in self._tasks:
            raise TaskNotFoundError(f"Task {task_id!r} not found")
        if depends_on not in self._tasks:
            raise TaskNotFoundError(f"Dependency {depends_on!r} not found")
        if task_id == depends_on:
            raise CyclicDependencyError(f"Task {task_id!r} cannot depend on itself")

        self._tasks[task_id].dependencies.add(depends_on)
        self._dependents[depends_on].add(task_id)

        # Check for cycles using DFS
        if self._has_cycle():
            self._tasks[task_id].dependencies.discard(depends_on)
            self._dependents[depends_on].discard(task_id)
            raise CyclicDependencyError(
                f"Adding dependency {depends_on!r} -> {task_id!r} creates a cycle"
            )

    def cancel_task(self, task_id: str) -> bool:
        """Cancel a pending or ready task. Returns True if cancelled."""
        task = self._tasks.get(task_id)
        if task is None:
            raise TaskNotFoundError(f"Task {task_id!r} not found")
        if task.state in (TaskState.PENDING, TaskState.READY):
            task.state = TaskState.CANCELLED
            return True
        return False

    def get_task(self, task_id: str) -> Task:
        """Retrieve a task by ID."""
        task = self._tasks.get(task_id)
        if task is None:
            raise TaskNotFoundError(f"Task {task_id!r} not found")
        return task

    def get_ready_tasks(self) -> list[Task]:
        """Return tasks whose dependencies are all satisfied, sorted by priority."""
        ready = []
        for task in self._tasks.values():
            if task.state != TaskState.PENDING:
                continue
            deps_satisfied = all(
                self._tasks[dep].state == TaskState.COMPLETED
                for dep in task.dependencies
                if dep in self._tasks
            )
            if deps_satisfied:
                ready.append(task)

        # Sort by priority descending (highest first)
        ready.sort(key=lambda t: t.priority.value, reverse=True)
        return ready

    def run_all(self) -> list[TaskResult]:
        """Execute all tasks in dependency + priority order.

        Returns a list of TaskResults for all tasks that were executed.
        Tasks that were cancelled or whose dependencies failed are skipped.
        """
        results = []
        max_iterations = len(self._tasks) * 3  # safety bound
        iteration = 0

        while iteration < max_iterations:
            iteration += 1
            ready = self.get_ready_tasks()
            if not ready:
                break

            batch = ready[: self._max_concurrent]
            for task in batch:
                result = self._execute_task(task)
                results.append(result)

                if result.state == TaskState.COMPLETED:
                    for callback in self._on_complete:
                        callback(result)
                elif result.state in (TaskState.FAILED, TaskState.TIMED_OUT):
                    for callback in self._on_fail:
                        callback(result)
                    # Cancel dependents of failed tasks
                    self._cascade_cancel(task.id)

        return results

    def on_complete(self, callback: Callable[[TaskResult], None]) -> None:
        """Register a callback invoked when any task completes successfully."""
        self._on_complete.append(callback)

    def on_fail(self, callback: Callable[[TaskResult], None]) -> None:
        """Register a callback invoked when any task fails."""
        self._on_fail.append(callback)

    def get_execution_order(self) -> list[str]:
        """Return the topological execution order (for inspection/debugging)."""
        visited: set[str] = set()
        order: list[str] = []

        def visit(task_id: str) -> None:
            if task_id in visited:
                return
            visited.add(task_id)
            task = self._tasks.get(task_id)
            if task is None:
                return
            for dep in task.dependencies:
                visit(dep)
            order.append(task_id)

        for tid in self._tasks:
            visit(tid)
        return order

    @property
    def task_count(self) -> int:
        return len(self._tasks)

    @property
    def pending_count(self) -> int:
        return sum(1 for t in self._tasks.values() if t.state == TaskState.PENDING)

    @property
    def completed_count(self) -> int:
        return sum(1 for t in self._tasks.values() if t.state == TaskState.COMPLETED)

    @property
    def failed_count(self) -> int:
        return sum(
            1
            for t in self._tasks.values()
            if t.state in (TaskState.FAILED, TaskState.TIMED_OUT)
        )

    def summary(self) -> dict[str, int]:
        """Return a count of tasks by state."""
        counts: dict[str, int] = defaultdict(int)
        for task in self._tasks.values():
            counts[task.state.name] += 1
        return dict(counts)

    def tasks_by_tag(self, tag: str) -> list[Task]:
        """Return all tasks that have the given tag."""
        return [t for t in self._tasks.values() if tag in t.tags]

    def _execute_task(self, task: Task) -> TaskResult:
        """Execute a single task with timeout and retry handling."""
        task.state = TaskState.RUNNING
        task._attempt += 1

        if task.fn is None:
            task.state = TaskState.COMPLETED
            result = TaskResult(
                task_id=task.id,
                state=TaskState.COMPLETED,
                attempts=task._attempt,
            )
            task.result = result
            return result

        start = time.monotonic()
        try:
            value = task.fn()
            duration = time.monotonic() - start

            if task.timeout_seconds > 0 and duration > task.timeout_seconds:
                task.state = TaskState.TIMED_OUT
                result = TaskResult(
                    task_id=task.id,
                    state=TaskState.TIMED_OUT,
                    error=f"Exceeded timeout of {task.timeout_seconds}s",
                    duration_seconds=duration,
                    attempts=task._attempt,
                )
            else:
                task.state = TaskState.COMPLETED
                result = TaskResult(
                    task_id=task.id,
                    state=TaskState.COMPLETED,
                    value=value,
                    duration_seconds=duration,
                    attempts=task._attempt,
                )
        except Exception as e:
            duration = time.monotonic() - start
            if task.retry_policy.should_retry(TaskState.FAILED, task._attempt):
                delay = task.retry_policy.delay_for_attempt(task._attempt - 1)
                logger.info(
                    "Task %s failed (attempt %d), retrying in %.1fs",
                    task.id, task._attempt, delay,
                )
                time.sleep(delay)
                task.state = TaskState.PENDING
                return self._execute_task(task)

            task.state = TaskState.FAILED
            result = TaskResult(
                task_id=task.id,
                state=TaskState.FAILED,
                error=str(e),
                duration_seconds=duration,
                attempts=task._attempt,
            )

        task.result = result
        return result

    def _cascade_cancel(self, failed_task_id: str) -> None:
        """Cancel all tasks that transitively depend on a failed task."""
        to_cancel = list(self._dependents.get(failed_task_id, set()))
        visited = set()
        while to_cancel:
            tid = to_cancel.pop()
            if tid in visited:
                continue
            visited.add(tid)
            task = self._tasks.get(tid)
            if task and task.state == TaskState.PENDING:
                task.state = TaskState.CANCELLED
                to_cancel.extend(self._dependents.get(tid, set()))

    def _has_cycle(self) -> bool:
        """Detect cycles in the dependency graph using iterative DFS."""
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {tid: WHITE for tid in self._tasks}

        for start in self._tasks:
            if color[start] != WHITE:
                continue
            stack = [(start, False)]
            while stack:
                node, processed = stack.pop()
                if processed:
                    color[node] = BLACK
                    continue
                if color[node] == GRAY:
                    return True
                color[node] = GRAY
                stack.append((node, True))
                task = self._tasks[node]
                for dep in task.dependencies:
                    if dep not in color:
                        continue
                    if color[dep] == GRAY:
                        return True
                    if color[dep] == WHITE:
                        stack.append((dep, False))
        return False
