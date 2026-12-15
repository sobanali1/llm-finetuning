"""Generate a small sample SFT dataset in chat format (JSONL).

Target behaviour: answer with code only - type hints, a one-line docstring,
and a trailing complexity comment. Easy to eyeball before vs after fine-tuning.

    uv run python scripts/make_dataset.py
"""

import json
import random
from pathlib import Path

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful coding assistant."

EXAMPLES = [
    ("Write a function to check if a string is a palindrome.", '''
def is_palindrome(s: str) -> bool:
    """Return True if s reads the same forwards and backwards, ignoring case and non-alphanumerics."""
    cleaned = [c.lower() for c in s if c.isalnum()]
    return cleaned == cleaned[::-1]

# Time: O(n) | Space: O(n)'''),
    ("Reverse a singly linked list.", '''
from typing import Optional


class ListNode:
    def __init__(self, val: int = 0, next: Optional["ListNode"] = None):
        self.val = val
        self.next = next


def reverse_list(head: Optional[ListNode]) -> Optional[ListNode]:
    """Reverse the linked list in place and return the new head."""
    prev = None
    while head:
        head.next, prev, head = prev, head, head.next
    return prev

# Time: O(n) | Space: O(1)'''),
    ("Implement binary search on a sorted list.", '''
def binary_search(nums: list[int], target: int) -> int:
    """Return the index of target in sorted nums, or -1 if absent."""
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

# Time: O(log n) | Space: O(1)'''),
    ("Write a function that returns the nth Fibonacci number.", '''
def fibonacci(n: int) -> int:
    """Return the nth Fibonacci number (fib(0) = 0, fib(1) = 1)."""
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a

# Time: O(n) | Space: O(1)'''),
    ("Find two numbers in a list that add up to a target and return their indices.", '''
def two_sum(nums: list[int], target: int) -> tuple[int, int] | None:
    """Return indices of the two numbers summing to target, or None."""
    seen: dict[int, int] = {}
    for i, x in enumerate(nums):
        if target - x in seen:
            return seen[target - x], i
        seen[x] = i
    return None

# Time: O(n) | Space: O(n)'''),
    ("Check whether a string of brackets is balanced.", '''
def is_balanced(s: str) -> bool:
    """Return True if every bracket in s is properly closed and nested."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for c in s:
        if c in "([{":
            stack.append(c)
        elif c in pairs:
            if not stack or stack.pop() != pairs[c]:
                return False
    return not stack

# Time: O(n) | Space: O(n)'''),
    ("Merge two sorted lists into one sorted list.", '''
def merge_sorted(a: list[int], b: list[int]) -> list[int]:
    """Merge two sorted lists into a single sorted list."""
    i = j = 0
    out: list[int] = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    return out + a[i:] + b[j:]

# Time: O(n + m) | Space: O(n + m)'''),
    ("Count the frequency of each word in a sentence.", '''
from collections import Counter


def word_frequencies(text: str) -> dict[str, int]:
    """Return a mapping of lowercase word to its count in text."""
    return dict(Counter(text.lower().split()))

# Time: O(n) | Space: O(n)'''),
    ("Write a function to compute the factorial of a number.", '''
def factorial(n: int) -> int:
    """Return n! for a non-negative integer n."""
    if n < 0:
        raise ValueError("n must be non-negative")
    result = 1
    for k in range(2, n + 1):
        result *= k
    return result

# Time: O(n) | Space: O(1)'''),
    ("Check if a number is prime.", '''
def is_prime(n: int) -> bool:
    """Return True if n is a prime number."""
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True

# Time: O(sqrt n) | Space: O(1)'''),
    ("Remove duplicates from a list while preserving order.", '''
def dedupe(items: list) -> list:
    """Return items with duplicates removed, keeping first occurrences in order."""
    return list(dict.fromkeys(items))

# Time: O(n) | Space: O(n)'''),
    ("Find the maximum subarray sum.", '''
def max_subarray(nums: list[int]) -> int:
    """Return the largest sum of any contiguous non-empty subarray (Kadane)."""
    best = cur = nums[0]
    for x in nums[1:]:
        cur = max(x, cur + x)
        best = max(best, cur)
    return best

# Time: O(n) | Space: O(1)'''),
    ("Check if two strings are anagrams.", '''
from collections import Counter


def are_anagrams(a: str, b: str) -> bool:
    """Return True if a and b contain the same characters with the same counts."""
    return Counter(a) == Counter(b)

# Time: O(n) | Space: O(n)'''),
    ("Flatten a nested list of arbitrary depth.", '''
from typing import Any, Iterator


def flatten(nested: list[Any]) -> Iterator[Any]:
    """Yield every non-list element of nested, depth first."""
    for item in nested:
        if isinstance(item, list):
            yield from flatten(item)
        else:
            yield item

# Time: O(n) | Space: O(d) where d is nesting depth'''),
    ("Implement a stack class with push, pop and peek.", '''
from typing import Generic, TypeVar

T = TypeVar("T")


class Stack(Generic[T]):
    """LIFO stack backed by a Python list."""

    def __init__(self) -> None:
        self._items: list[T] = []

    def push(self, item: T) -> None:
        self._items.append(item)

    def pop(self) -> T:
        return self._items.pop()

    def peek(self) -> T:
        return self._items[-1]

    def __len__(self) -> int:
        return len(self._items)

# Time: O(1) per operation | Space: O(n)'''),
    ("Write a function that returns the greatest common divisor of two integers.", '''
def gcd(a: int, b: int) -> int:
    """Return the greatest common divisor of a and b (Euclid)."""
    while b:
        a, b = b, a % b
    return abs(a)

# Time: O(log min(a, b)) | Space: O(1)'''),
    ("Rotate a list to the right by k steps.", '''
def rotate_right(nums: list[int], k: int) -> list[int]:
    """Return nums rotated right by k positions."""
    if not nums:
        return nums
    k %= len(nums)
    return nums[-k:] + nums[:-k]

# Time: O(n) | Space: O(n)'''),
    ("Find the first non-repeating character in a string.", '''
from collections import Counter


def first_unique_char(s: str) -> str | None:
    """Return the first character that appears exactly once in s, or None."""
    counts = Counter(s)
    return next((c for c in s if counts[c] == 1), None)

# Time: O(n) | Space: O(k) for k distinct characters'''),
    ("Write a function to transpose a matrix.", '''
def transpose(matrix: list[list[int]]) -> list[list[int]]:
    """Return the transpose of a rectangular matrix."""
    return [list(row) for row in zip(*matrix)]

# Time: O(r * c) | Space: O(r * c)'''),
    ("Convert a Roman numeral to an integer.", '''
def roman_to_int(s: str) -> int:
    """Convert a valid Roman numeral string to its integer value."""
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for i, c in enumerate(s):
        v = values[c]
        if i + 1 < len(s) and values[s[i + 1]] > v:
            total -= v
        else:
            total += v
    return total

# Time: O(n) | Space: O(1)'''),
    ("Implement bubble sort.", '''
def bubble_sort(nums: list[int]) -> list[int]:
    """Return a sorted copy of nums using bubble sort."""
    arr = nums[:]
    for end in range(len(arr) - 1, 0, -1):
        swapped = False
        for i in range(end):
            if arr[i] > arr[i + 1]:
                arr[i], arr[i + 1] = arr[i + 1], arr[i]
                swapped = True
        if not swapped:
            break
    return arr

# Time: O(n^2) | Space: O(n)'''),
    ("Implement merge sort.", '''
def merge_sort(nums: list[int]) -> list[int]:
    """Return a sorted copy of nums using merge sort."""
    if len(nums) <= 1:
        return nums[:]
    mid = len(nums) // 2
    left, right = merge_sort(nums[:mid]), merge_sort(nums[mid:])
    out: list[int] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    return out + left[i:] + right[j:]

# Time: O(n log n) | Space: O(n)'''),
    ("Find the longest common prefix among a list of strings.", '''
def longest_common_prefix(words: list[str]) -> str:
    """Return the longest prefix shared by all strings in words."""
    if not words:
        return ""
    prefix = min(words, key=len)
    for w in words:
        while not w.startswith(prefix):
            prefix = prefix[:-1]
    return prefix

# Time: O(n * m) | Space: O(m)'''),
    ("Count the number of vowels in a string.", '''
def count_vowels(s: str) -> int:
    """Return how many vowels (a, e, i, o, u) appear in s, case-insensitive."""
    return sum(1 for c in s.lower() if c in "aeiou")

# Time: O(n) | Space: O(1)'''),
    ("Write a function that checks if a binary tree is height balanced.", '''
from typing import Optional


class TreeNode:
    def __init__(self, val: int = 0, left: Optional["TreeNode"] = None, right: Optional["TreeNode"] = None):
        self.val, self.left, self.right = val, left, right


def is_balanced_tree(root: Optional[TreeNode]) -> bool:
    """Return True if every node's subtrees differ in height by at most one."""
    def height(node: Optional[TreeNode]) -> int:
        if not node:
            return 0
        lh, rh = height(node.left), height(node.right)
        if lh < 0 or rh < 0 or abs(lh - rh) > 1:
            return -1
        return 1 + max(lh, rh)

    return height(root) >= 0

# Time: O(n) | Space: O(h)'''),
    ("Compute the maximum depth of a binary tree.", '''
from typing import Optional


class TreeNode:
    def __init__(self, val: int = 0, left: Optional["TreeNode"] = None, right: Optional["TreeNode"] = None):
        self.val, self.left, self.right = val, left, right


def max_depth(root: Optional[TreeNode]) -> int:
    """Return the number of nodes on the longest root-to-leaf path."""
    if not root:
        return 0
    return 1 + max(max_depth(root.left), max_depth(root.right))

# Time: O(n) | Space: O(h)'''),
    ("Write a function to chunk a list into pieces of size n.", '''
def chunk(items: list, n: int) -> list[list]:
    """Split items into consecutive sublists of length n (last may be shorter)."""
    return [items[i:i + n] for i in range(0, len(items), n)]

# Time: O(len(items)) | Space: O(len(items))'''),
    ("Implement an LRU cache with get and put.", '''
from collections import OrderedDict


class LRUCache:
    """Fixed-capacity cache that evicts the least recently used key."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._data: OrderedDict[int, int] = OrderedDict()

    def get(self, key: int) -> int:
        if key not in self._data:
            return -1
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: int, value: int) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)

# Time: O(1) per operation | Space: O(capacity)'''),
    ("Return all permutations of a list.", '''
def permutations(items: list) -> list[list]:
    """Return every ordering of items."""
    if len(items) <= 1:
        return [items[:]]
    out = []
    for i, x in enumerate(items):
        for rest in permutations(items[:i] + items[i + 1:]):
            out.append([x] + rest)
    return out

# Time: O(n * n!) | Space: O(n * n!)'''),
    ("Find the missing number in a list containing 0..n with one number missing.", '''
def missing_number(nums: list[int]) -> int:
    """Return the single value from 0..len(nums) that is absent from nums."""
    n = len(nums)
    return n * (n + 1) // 2 - sum(nums)

# Time: O(n) | Space: O(1)'''),
    ("Write a function that converts a string to title case without using str.title().", '''
def to_title_case(s: str) -> str:
    """Capitalise the first letter of each space-separated word in s."""
    return " ".join(w[:1].upper() + w[1:].lower() for w in s.split(" "))

# Time: O(n) | Space: O(n)'''),
    ("Check if a year is a leap year.", '''
def is_leap_year(year: int) -> bool:
    """Return True if year is a Gregorian leap year."""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)

# Time: O(1) | Space: O(1)'''),
    ("Find all pairs in a list whose sum equals a target.", '''
def pairs_with_sum(nums: list[int], target: int) -> list[tuple[int, int]]:
    """Return unique (a, b) pairs with a <= b and a + b == target."""
    seen: set[int] = set()
    pairs: set[tuple[int, int]] = set()
    for x in nums:
        if target - x in seen:
            pairs.add((min(x, target - x), max(x, target - x)))
        seen.add(x)
    return sorted(pairs)

# Time: O(n log n) | Space: O(n)'''),
    ("Write a function that computes the moving average of a list with window size k.", '''
def moving_average(nums: list[float], k: int) -> list[float]:
    """Return the average of each length-k window of nums."""
    if k <= 0 or k > len(nums):
        return []
    window = sum(nums[:k])
    out = [window / k]
    for i in range(k, len(nums)):
        window += nums[i] - nums[i - k]
        out.append(window / k)
    return out

# Time: O(n) | Space: O(n)'''),
    ("Validate an email address with a simple regex.", '''
import re

EMAIL_RE = re.compile(r"^[\\w.+-]+@[\\w-]+(\\.[\\w-]+)+$")


def is_valid_email(email: str) -> bool:
    """Return True if email matches a basic user@domain.tld pattern."""
    return bool(EMAIL_RE.match(email))

# Time: O(n) | Space: O(1)'''),
    ("Implement a queue using two stacks.", '''
class QueueWithStacks:
    """FIFO queue built from two LIFO stacks."""

    def __init__(self) -> None:
        self._in: list[int] = []
        self._out: list[int] = []

    def enqueue(self, x: int) -> None:
        self._in.append(x)

    def dequeue(self) -> int:
        if not self._out:
            while self._in:
                self._out.append(self._in.pop())
        return self._out.pop()

# Time: amortised O(1) per operation | Space: O(n)'''),
    ("Write a function to count the islands in a 2D grid of '1's and '0's.", '''
def count_islands(grid: list[list[str]]) -> int:
    """Return the number of 4-connected groups of '1' cells in grid."""
    rows, cols = len(grid), len(grid[0]) if grid else 0
    seen: set[tuple[int, int]] = set()

    def sink(r: int, c: int) -> None:
        stack = [(r, c)]
        while stack:
            r, c = stack.pop()
            if 0 <= r < rows and 0 <= c < cols and grid[r][c] == "1" and (r, c) not in seen:
                seen.add((r, c))
                stack.extend([(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)])

    count = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == "1" and (r, c) not in seen:
                sink(r, c)
                count += 1
    return count

# Time: O(r * c) | Space: O(r * c)'''),
    ("Return the k largest elements of a list.", '''
import heapq


def k_largest(nums: list[int], k: int) -> list[int]:
    """Return the k largest values in nums, largest first."""
    return heapq.nlargest(k, nums)

# Time: O(n log k) | Space: O(k)'''),
    ("Write a function that checks if a list is sorted.", '''
def is_sorted(nums: list[int]) -> bool:
    """Return True if nums is in non-decreasing order."""
    return all(a <= b for a, b in zip(nums, nums[1:]))

# Time: O(n) | Space: O(1)'''),
    ("Compress a string using run-length encoding.", '''
def run_length_encode(s: str) -> str:
    """Encode s as char+count runs, e.g. 'aaab' -> 'a3b1'."""
    if not s:
        return ""
    out: list[str] = []
    prev, count = s[0], 1
    for c in s[1:]:
        if c == prev:
            count += 1
        else:
            out.append(f"{prev}{count}")
            prev, count = c, 1
    out.append(f"{prev}{count}")
    return "".join(out)

# Time: O(n) | Space: O(n)'''),
]


def to_record(prompt: str, code: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"```python\n{code.strip()}\n```"},
        ]
    }


def main():
    random.seed(0)
    records = [to_record(p, c) for p, c in EXAMPLES]
    random.shuffle(records)
    n_eval = 4
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    for name, rows in [("train", records[n_eval:]), ("eval", records[:n_eval])]:
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows)} examples to {out_dir / f'{name}.jsonl'}")


if __name__ == "__main__":
    main()
