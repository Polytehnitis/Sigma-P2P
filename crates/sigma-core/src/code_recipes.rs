//! Sigma's own small programs for common tasks, in Python, Rust, C, C++ and Dart. Each is a
//! complete program (a function and a `main` that shows it) and is compiled and run by the tests
//! wherever the language's toolchain is installed.

/// A task Sigma can write in every language it knows.
pub struct Recipe {
    pub name: &'static str,
    /// Groups of words (stemmed when matched); a task matches when it has a word of every group.
    pub keys: &'static [&'static [&'static str]],
    /// In [`super::Lang::ALL`]'s order: Python, Rust, C, C++, Dart.
    pub code: [&'static str; 5],
    /// What the program prints when it runs without arguments or input.
    pub prints: &'static str,
}

pub const RECIPES: &[Recipe] = &[
    Recipe {
        name: "hello world",
        keys: &[&["hello"]],
        prints: "Hello, world!",
        code: [
            r#"def main() -> None:
    print("Hello, world!")


if __name__ == "__main__":
    main()
"#,
            r#"fn main() {
    println!("Hello, world!");
}
"#,
            r#"#include <stdio.h>

int main(void) {
    printf("Hello, world!\n");
    return 0;
}
"#,
            r#"#include <iostream>

int main() {
    std::cout << "Hello, world!\n";
    return 0;
}
"#,
            r#"void main() {
  print('Hello, world!');
}
"#,
        ],
    },
    Recipe {
        name: "read a file",
        keys: &[&["read", "open", "load", "print", "show", "display", "content"], &["file"]],
        prints: "",
        code: [
            r#"import sys


def read_file(path: str) -> str:
    """Returns the whole text of the file at `path`."""
    with open(path, encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "input.txt"
    try:
        print(read_file(path), end="")
    except OSError as e:
        print(f"could not read {path}: {e}", file=sys.stderr)
"#,
            r#"use std::fs;
use std::io;

/// Returns the whole text of the file at `path`.
fn read_file(path: &str) -> io::Result<String> {
    fs::read_to_string(path)
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "input.txt".to_string());
    match read_file(&path) {
        Ok(text) => print!("{text}"),
        Err(e) => eprintln!("could not read {path}: {e}"),
    }
}
"#,
            r#"#include <stdio.h>

/* Prints the file at `path`; returns 0, or -1 when it cannot be opened. */
static int print_file(const char *path) {
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        return -1;
    }
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) {
        fwrite(buf, 1, n, stdout);
    }
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "input.txt";
    if (print_file(path) != 0) {
        perror(path);
    }
    return 0;
}
"#,
            r#"#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>

// Returns the whole text of the file at `path`, or nothing when it cannot be opened.
std::optional<std::string> read_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        return std::nullopt;
    }
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

int main(int argc, char** argv) {
    std::string path = argc > 1 ? argv[1] : "input.txt";
    if (auto text = read_file(path)) {
        std::cout << *text;
    } else {
        std::cerr << "could not read " << path << '\n';
    }
    return 0;
}
"#,
            r#"import 'dart:io';

/// Returns the whole text of the file at [path].
String readFile(String path) => File(path).readAsStringSync();

void main(List<String> args) {
  final path = args.isNotEmpty ? args[0] : 'input.txt';
  try {
    stdout.write(readFile(path));
  } on FileSystemException catch (e) {
    stderr.writeln('could not read $path: ${e.message}');
  }
}
"#,
        ],
    },
    Recipe {
        name: "write a file",
        keys: &[&["write", "save", "create", "store"], &["file"]],
        prints: "wrote output.txt",
        code: [
            r#"import sys


def write_file(path: str, text: str) -> None:
    """Writes `text` to the file at `path`, replacing what was there."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "output.txt"
    write_file(path, "Hello from Sigma.\n")
    print(f"wrote {path}")
"#,
            r#"use std::fs;
use std::io;

/// Writes `text` to the file at `path`, replacing what was there.
fn write_file(path: &str, text: &str) -> io::Result<()> {
    fs::write(path, text)
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "output.txt".to_string());
    match write_file(&path, "Hello from Sigma.\n") {
        Ok(()) => println!("wrote {path}"),
        Err(e) => eprintln!("could not write {path}: {e}"),
    }
}
"#,
            r#"#include <stdio.h>

/* Writes `text` to the file at `path`; returns 0, or -1 on failure. */
static int write_file(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    if (f == NULL) {
        return -1;
    }
    int failed = fputs(text, f) == EOF;
    failed |= fclose(f) != 0;
    return failed ? -1 : 0;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "output.txt";
    if (write_file(path, "Hello from Sigma.\n") != 0) {
        perror(path);
        return 1;
    }
    printf("wrote %s\n", path);
    return 0;
}
"#,
            r#"#include <fstream>
#include <iostream>
#include <string>

// Writes `text` to the file at `path`, replacing what was there. Returns false on failure.
bool write_file(const std::string& path, const std::string& text) {
    std::ofstream out(path);
    out << text;
    return static_cast<bool>(out);
}

int main(int argc, char** argv) {
    std::string path = argc > 1 ? argv[1] : "output.txt";
    if (!write_file(path, "Hello from Sigma.\n")) {
        std::cerr << "could not write " << path << '\n';
        return 1;
    }
    std::cout << "wrote " << path << '\n';
    return 0;
}
"#,
            r#"import 'dart:io';

/// Writes [text] to the file at [path], replacing what was there.
void writeFile(String path, String text) => File(path).writeAsStringSync(text);

void main(List<String> args) {
  final path = args.isNotEmpty ? args[0] : 'output.txt';
  writeFile(path, 'Hello from Sigma.\n');
  print('wrote $path');
}
"#,
        ],
    },
    Recipe {
        name: "count the lines of a file",
        keys: &[&["count", "number", "how"], &["line"], &["file"]],
        prints: "",
        code: [
            r#"import sys


def count_lines(path: str) -> int:
    """Returns how many lines the file at `path` has."""
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "input.txt"
    try:
        print(f"{path}: {count_lines(path)} lines")
    except OSError as e:
        print(f"could not read {path}: {e}", file=sys.stderr)
"#,
            r#"use std::fs::File;
use std::io::{self, BufRead, BufReader};

/// Returns how many lines the file at `path` has.
fn count_lines(path: &str) -> io::Result<usize> {
    let reader = BufReader::new(File::open(path)?);
    let mut n = 0;
    for line in reader.lines() {
        line?;
        n += 1;
    }
    Ok(n)
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "input.txt".to_string());
    match count_lines(&path) {
        Ok(n) => println!("{path}: {n} lines"),
        Err(e) => eprintln!("could not read {path}: {e}"),
    }
}
"#,
            r#"#include <stdio.h>

/* Returns how many lines the file at `path` has, or -1 when it cannot be opened. */
static long count_lines(const char *path) {
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        return -1;
    }
    long lines = 0;
    int c, last = '\n';
    while ((c = fgetc(f)) != EOF) {
        if (c == '\n') {
            lines++;
        }
        last = c;
    }
    if (last != '\n') {
        lines++; /* a last line without a newline */
    }
    fclose(f);
    return lines;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "input.txt";
    long n = count_lines(path);
    if (n < 0) {
        perror(path);
        return 1;
    }
    printf("%s: %ld lines\n", path, n);
    return 0;
}
"#,
            r#"#include <fstream>
#include <iostream>
#include <string>

// Returns how many lines the file at `path` has, or -1 when it cannot be opened.
long count_lines(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        return -1;
    }
    long n = 0;
    for (std::string line; std::getline(in, line);) {
        ++n;
    }
    return n;
}

int main(int argc, char** argv) {
    std::string path = argc > 1 ? argv[1] : "input.txt";
    long n = count_lines(path);
    if (n < 0) {
        std::cerr << "could not read " << path << '\n';
        return 1;
    }
    std::cout << path << ": " << n << " lines\n";
    return 0;
}
"#,
            r#"import 'dart:io';

/// Returns how many lines the file at [path] has.
int countLines(String path) => File(path).readAsLinesSync().length;

void main(List<String> args) {
  final path = args.isNotEmpty ? args[0] : 'input.txt';
  try {
    print('$path: ${countLines(path)} lines');
  } on FileSystemException catch (e) {
    stderr.writeln('could not read $path: ${e.message}');
  }
}
"#,
        ],
    },
    Recipe {
        name: "sort numbers",
        keys: &[&["sort", "order", "arrange"], &["number", "list", "array", "vector", "integer", "int", "value"]],
        prints: "[1, 2, 3, 5, 8]",
        code: [
            r#"def sort_numbers(numbers: list[int]) -> list[int]:
    """Returns the numbers from smallest to largest."""
    return sorted(numbers)


if __name__ == "__main__":
    print(sort_numbers([5, 3, 8, 1, 2]))
"#,
            r#"/// Sorts the numbers from smallest to largest.
fn sort_numbers(numbers: &mut [i64]) {
    numbers.sort_unstable();
}

fn main() {
    let mut numbers = vec![5, 3, 8, 1, 2];
    sort_numbers(&mut numbers);
    println!("{numbers:?}");
}
"#,
            r#"#include <stdio.h>
#include <stdlib.h>

static int compare_ints(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

/* Sorts the `n` numbers from smallest to largest. */
static void sort_numbers(int *numbers, size_t n) {
    qsort(numbers, n, sizeof numbers[0], compare_ints);
}

int main(void) {
    int numbers[] = {5, 3, 8, 1, 2};
    size_t n = sizeof numbers / sizeof numbers[0];
    sort_numbers(numbers, n);
    printf("[");
    for (size_t i = 0; i < n; i++) {
        printf(i ? ", %d" : "%d", numbers[i]);
    }
    printf("]\n");
    return 0;
}
"#,
            r#"#include <algorithm>
#include <iostream>
#include <vector>

// Sorts the numbers from smallest to largest.
void sort_numbers(std::vector<int>& numbers) {
    std::sort(numbers.begin(), numbers.end());
}

int main() {
    std::vector<int> numbers{5, 3, 8, 1, 2};
    sort_numbers(numbers);
    std::cout << '[';
    for (std::size_t i = 0; i < numbers.size(); ++i) {
        std::cout << (i ? ", " : "") << numbers[i];
    }
    std::cout << "]\n";
    return 0;
}
"#,
            r#"/// Returns the numbers from smallest to largest.
List<int> sortNumbers(List<int> numbers) => [...numbers]..sort();

void main() {
  print(sortNumbers([5, 3, 8, 1, 2]));
}
"#,
        ],
    },
    Recipe {
        name: "reverse a string",
        keys: &[&["reverse", "backward"], &["string", "text", "word", "str"]],
        prints: "amgis",
        code: [
            r#"def reverse_string(text: str) -> str:
    """Returns `text` backwards."""
    return text[::-1]


if __name__ == "__main__":
    print(reverse_string("sigma"))
"#,
            r#"/// Returns `text` backwards (by characters).
fn reverse_string(text: &str) -> String {
    text.chars().rev().collect()
}

fn main() {
    println!("{}", reverse_string("sigma"));
}
"#,
            r#"#include <stdio.h>
#include <string.h>

/* Reverses the bytes of `text` in place. */
static void reverse_string(char *text) {
    size_t n = strlen(text);
    for (size_t i = 0; i < n / 2; i++) {
        char c = text[i];
        text[i] = text[n - 1 - i];
        text[n - 1 - i] = c;
    }
}

int main(void) {
    char text[] = "sigma";
    reverse_string(text);
    printf("%s\n", text);
    return 0;
}
"#,
            r#"#include <iostream>
#include <string>

// Returns `text` backwards.
std::string reverse_string(const std::string& text) {
    return std::string(text.rbegin(), text.rend());
}

int main() {
    std::cout << reverse_string("sigma") << '\n';
    return 0;
}
"#,
            r#"/// Returns [text] backwards (by characters).
String reverseString(String text) => String.fromCharCodes(text.runes.toList().reversed);

void main() {
  print(reverseString('sigma'));
}
"#,
        ],
    },
    Recipe {
        name: "sum numbers",
        keys: &[&["sum", "total", "add"], &["number", "list", "array", "vector", "integer", "value", "element"]],
        prints: "19",
        code: [
            r#"def sum_numbers(numbers: list[int]) -> int:
    """Returns the sum of the numbers."""
    return sum(numbers)


if __name__ == "__main__":
    print(sum_numbers([5, 3, 8, 1, 2]))
"#,
            r#"/// Returns the sum of the numbers.
fn sum_numbers(numbers: &[i64]) -> i64 {
    numbers.iter().sum()
}

fn main() {
    println!("{}", sum_numbers(&[5, 3, 8, 1, 2]));
}
"#,
            r#"#include <stdio.h>

/* Returns the sum of the `n` numbers. */
static long sum_numbers(const int *numbers, size_t n) {
    long total = 0;
    for (size_t i = 0; i < n; i++) {
        total += numbers[i];
    }
    return total;
}

int main(void) {
    int numbers[] = {5, 3, 8, 1, 2};
    printf("%ld\n", sum_numbers(numbers, sizeof numbers / sizeof numbers[0]));
    return 0;
}
"#,
            r#"#include <iostream>
#include <numeric>
#include <vector>

// Returns the sum of the numbers.
long sum_numbers(const std::vector<int>& numbers) {
    return std::accumulate(numbers.begin(), numbers.end(), 0L);
}

int main() {
    std::cout << sum_numbers({5, 3, 8, 1, 2}) << '\n';
    return 0;
}
"#,
            r#"/// Returns the sum of the numbers.
int sumNumbers(List<int> numbers) => numbers.fold(0, (a, b) => a + b);

void main() {
  print(sumNumbers([5, 3, 8, 1, 2]));
}
"#,
        ],
    },
    Recipe {
        name: "find the largest number",
        keys: &[
            &["largest", "biggest", "maximum", "max", "greatest"],
            &["number", "list", "array", "vector", "value", "element"],
        ],
        prints: "8",
        code: [
            r#"def largest(numbers: list[int]) -> int:
    """Returns the largest of the numbers (there must be at least one)."""
    return max(numbers)


if __name__ == "__main__":
    print(largest([5, 3, 8, 1, 2]))
"#,
            r#"/// Returns the largest of the numbers, or `None` when there are none.
fn largest(numbers: &[i64]) -> Option<i64> {
    numbers.iter().copied().max()
}

fn main() {
    match largest(&[5, 3, 8, 1, 2]) {
        Some(n) => println!("{n}"),
        None => println!("no numbers"),
    }
}
"#,
            r#"#include <stdio.h>

/* Returns the largest of the `n` numbers (n must be at least 1). */
static int largest(const int *numbers, size_t n) {
    int best = numbers[0];
    for (size_t i = 1; i < n; i++) {
        if (numbers[i] > best) {
            best = numbers[i];
        }
    }
    return best;
}

int main(void) {
    int numbers[] = {5, 3, 8, 1, 2};
    printf("%d\n", largest(numbers, sizeof numbers / sizeof numbers[0]));
    return 0;
}
"#,
            r#"#include <algorithm>
#include <iostream>
#include <vector>

// Returns the largest of the numbers (there must be at least one).
int largest(const std::vector<int>& numbers) {
    return *std::max_element(numbers.begin(), numbers.end());
}

int main() {
    std::cout << largest({5, 3, 8, 1, 2}) << '\n';
    return 0;
}
"#,
            r#"import 'dart:math';

/// Returns the largest of the numbers (there must be at least one).
int largest(List<int> numbers) => numbers.reduce(max);

void main() {
  print(largest([5, 3, 8, 1, 2]));
}
"#,
        ],
    },
    Recipe {
        name: "fibonacci numbers",
        keys: &[&["fibonacci", "fib"]],
        prints: "0 1 1 2 3 5 8 13 21 34",
        code: [
            r#"def fibonacci(n: int) -> list[int]:
    """Returns the first `n` Fibonacci numbers."""
    out, a, b = [], 0, 1
    for _ in range(n):
        out.append(a)
        a, b = b, a + b
    return out


if __name__ == "__main__":
    print(" ".join(map(str, fibonacci(10))))
"#,
            r#"/// Returns the first `n` Fibonacci numbers.
fn fibonacci(n: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(n);
    let (mut a, mut b) = (0u64, 1u64);
    for _ in 0..n {
        out.push(a);
        (a, b) = (b, a + b);
    }
    out
}

fn main() {
    let numbers: Vec<String> = fibonacci(10).iter().map(|n| n.to_string()).collect();
    println!("{}", numbers.join(" "));
}
"#,
            r#"#include <stdio.h>

/* Writes the first `n` Fibonacci numbers to `out`. */
static void fibonacci(unsigned long long *out, int n) {
    unsigned long long a = 0, b = 1;
    for (int i = 0; i < n; i++) {
        out[i] = a;
        unsigned long long next = a + b;
        a = b;
        b = next;
    }
}

int main(void) {
    unsigned long long numbers[10];
    fibonacci(numbers, 10);
    for (int i = 0; i < 10; i++) {
        printf(i ? " %llu" : "%llu", numbers[i]);
    }
    printf("\n");
    return 0;
}
"#,
            r#"#include <cstdint>
#include <iostream>
#include <vector>

// Returns the first `n` Fibonacci numbers.
std::vector<std::uint64_t> fibonacci(std::size_t n) {
    std::vector<std::uint64_t> out;
    std::uint64_t a = 0, b = 1;
    for (std::size_t i = 0; i < n; ++i) {
        out.push_back(a);
        std::uint64_t next = a + b;
        a = b;
        b = next;
    }
    return out;
}

int main() {
    auto numbers = fibonacci(10);
    for (std::size_t i = 0; i < numbers.size(); ++i) {
        std::cout << (i ? " " : "") << numbers[i];
    }
    std::cout << '\n';
    return 0;
}
"#,
            r#"/// Returns the first [n] Fibonacci numbers.
List<int> fibonacci(int n) {
  final out = <int>[];
  var a = 0, b = 1;
  for (var i = 0; i < n; i++) {
    out.add(a);
    final next = a + b;
    a = b;
    b = next;
  }
  return out;
}

void main() {
  print(fibonacci(10).join(' '));
}
"#,
        ],
    },
    Recipe {
        name: "factorial",
        keys: &[&["factorial"]],
        prints: "3628800",
        code: [
            r#"def factorial(n: int) -> int:
    """Returns n! (1 for 0)."""
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result


if __name__ == "__main__":
    print(factorial(10))
"#,
            r#"/// Returns n!, or `None` when it does not fit in a u64.
fn factorial(n: u64) -> Option<u64> {
    (2..=n).try_fold(1u64, |acc, i| acc.checked_mul(i))
}

fn main() {
    match factorial(10) {
        Some(f) => println!("{f}"),
        None => println!("too large"),
    }
}
"#,
            r#"#include <stdio.h>

/* Returns n! (it fits in 64 bits up to n = 20). */
static unsigned long long factorial(unsigned n) {
    unsigned long long result = 1;
    for (unsigned i = 2; i <= n; i++) {
        result *= i;
    }
    return result;
}

int main(void) {
    printf("%llu\n", factorial(10));
    return 0;
}
"#,
            r#"#include <cstdint>
#include <iostream>

// Returns n! (it fits in 64 bits up to n = 20).
std::uint64_t factorial(unsigned n) {
    std::uint64_t result = 1;
    for (unsigned i = 2; i <= n; ++i) {
        result *= i;
    }
    return result;
}

int main() {
    std::cout << factorial(10) << '\n';
    return 0;
}
"#,
            r#"/// Returns n! (exact up to n = 20 on native platforms).
int factorial(int n) {
  var result = 1;
  for (var i = 2; i <= n; i++) {
    result *= i;
  }
  return result;
}

void main() {
  print(factorial(10));
}
"#,
        ],
    },
    Recipe {
        name: "check for a prime number",
        keys: &[&["prime"]],
        prints: "2 3 5 7 11 13 17 19 23 29",
        code: [
            r#"def is_prime(n: int) -> bool:
    """Whether `n` is a prime number."""
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


if __name__ == "__main__":
    print(" ".join(str(n) for n in range(30) if is_prime(n)))
"#,
            r#"/// Whether `n` is a prime number.
fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    let mut i = 2;
    while i * i <= n {
        if n % i == 0 {
            return false;
        }
        i += 1;
    }
    true
}

fn main() {
    let primes: Vec<String> = (0..30).filter(|&n| is_prime(n)).map(|n| n.to_string()).collect();
    println!("{}", primes.join(" "));
}
"#,
            r#"#include <stdbool.h>
#include <stdio.h>

/* Whether `n` is a prime number. */
static bool is_prime(unsigned long n) {
    if (n < 2) {
        return false;
    }
    for (unsigned long i = 2; i * i <= n; i++) {
        if (n % i == 0) {
            return false;
        }
    }
    return true;
}

int main(void) {
    int first = 1;
    for (unsigned long n = 0; n < 30; n++) {
        if (is_prime(n)) {
            printf(first ? "%lu" : " %lu", n);
            first = 0;
        }
    }
    printf("\n");
    return 0;
}
"#,
            r#"#include <iostream>

// Whether `n` is a prime number.
bool is_prime(unsigned long n) {
    if (n < 2) {
        return false;
    }
    for (unsigned long i = 2; i * i <= n; ++i) {
        if (n % i == 0) {
            return false;
        }
    }
    return true;
}

int main() {
    bool first = true;
    for (unsigned long n = 0; n < 30; ++n) {
        if (is_prime(n)) {
            std::cout << (first ? "" : " ") << n;
            first = false;
        }
    }
    std::cout << '\n';
    return 0;
}
"#,
            r#"/// Whether [n] is a prime number.
bool isPrime(int n) {
  if (n < 2) return false;
  for (var i = 2; i * i <= n; i++) {
    if (n % i == 0) return false;
  }
  return true;
}

void main() {
  print([for (var n = 0; n < 30; n++) if (isPrime(n)) n].join(' '));
}
"#,
        ],
    },
    Recipe {
        name: "count words",
        keys: &[&["count", "frequency", "occurrence", "often", "tally"], &["word"]],
        prints: "the: 3",
        code: [
            r#"from collections import Counter


def count_words(text: str) -> Counter[str]:
    """How often each word (lowercase) occurs in `text`."""
    return Counter(text.lower().split())


if __name__ == "__main__":
    counts = count_words("the cat and the dog and the bird")
    for word, n in counts.most_common():
        print(f"{word}: {n}")
"#,
            r#"use std::collections::HashMap;

/// How often each word (lowercase) occurs in `text`.
fn count_words(text: &str) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for word in text.split_whitespace() {
        *counts.entry(word.to_lowercase()).or_insert(0) += 1;
    }
    counts
}

fn main() {
    let mut counts: Vec<(String, usize)> = count_words("the cat and the dog and the bird").into_iter().collect();
    counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    for (word, n) in counts {
        println!("{word}: {n}");
    }
}
"#,
            r#"#include <stdio.h>
#include <string.h>

#define MAX_WORDS 256

struct count {
    char word[64];
    int n;
};

/* Counts the words of `text` (separated by spaces) into `counts`; returns how many differ. */
static int count_words(const char *text, struct count *counts) {
    int distinct = 0;
    char buf[1024];
    strncpy(buf, text, sizeof buf - 1);
    buf[sizeof buf - 1] = '\0';
    for (char *w = strtok(buf, " \t\n"); w != NULL; w = strtok(NULL, " \t\n")) {
        int i = 0;
        while (i < distinct && strcmp(counts[i].word, w) != 0) {
            i++;
        }
        if (i == distinct) {
            if (distinct == MAX_WORDS) {
                continue;
            }
            snprintf(counts[i].word, sizeof counts[i].word, "%s", w);
            counts[i].n = 0;
            distinct++;
        }
        counts[i].n++;
    }
    return distinct;
}

int main(void) {
    struct count counts[MAX_WORDS];
    int n = count_words("the cat and the dog and the bird", counts);
    for (int i = 0; i < n; i++) {
        printf("%s: %d\n", counts[i].word, counts[i].n);
    }
    return 0;
}
"#,
            r#"#include <iostream>
#include <map>
#include <sstream>
#include <string>

// How often each word occurs in `text`.
std::map<std::string, int> count_words(const std::string& text) {
    std::map<std::string, int> counts;
    std::istringstream in(text);
    for (std::string word; in >> word;) {
        ++counts[word];
    }
    return counts;
}

int main() {
    for (const auto& [word, n] : count_words("the cat and the dog and the bird")) {
        std::cout << word << ": " << n << '\n';
    }
    return 0;
}
"#,
            r#"/// How often each word (lowercase) occurs in [text].
Map<String, int> countWords(String text) {
  final counts = <String, int>{};
  for (final word in text.toLowerCase().split(RegExp(r'\s+'))) {
    if (word.isEmpty) continue;
    counts[word] = (counts[word] ?? 0) + 1;
  }
  return counts;
}

void main() {
  countWords('the cat and the dog and the bird').forEach((word, n) => print('$word: $n'));
}
"#,
        ],
    },
    Recipe {
        name: "read command-line arguments",
        keys: &[&["argument", "arg", "argv", "parameter", "option"]],
        prints: "0 arguments",
        code: [
            r#"import sys


def main(args: list[str]) -> None:
    print(f"{len(args)} arguments")
    for i, arg in enumerate(args, 1):
        print(f"{i}: {arg}")


if __name__ == "__main__":
    main(sys.argv[1:])
"#,
            r#"fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    println!("{} arguments", args.len());
    for (i, arg) in args.iter().enumerate() {
        println!("{}: {arg}", i + 1);
    }
}
"#,
            r#"#include <stdio.h>

int main(int argc, char **argv) {
    printf("%d arguments\n", argc - 1);
    for (int i = 1; i < argc; i++) {
        printf("%d: %s\n", i, argv[i]);
    }
    return 0;
}
"#,
            r#"#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    std::cout << args.size() << " arguments\n";
    for (std::size_t i = 0; i < args.size(); ++i) {
        std::cout << i + 1 << ": " << args[i] << '\n';
    }
    return 0;
}
"#,
            r#"void main(List<String> args) {
  print('${args.length} arguments');
  for (var i = 0; i < args.length; i++) {
    print('${i + 1}: ${args[i]}');
  }
}
"#,
        ],
    },
    Recipe {
        name: "read input from the user",
        keys: &[&["read", "ask", "get", "prompt", "take"], &["input", "stdin", "user", "name", "keyboard", "console"]],
        prints: "What is your name?",
        code: [
            r#"def ask(prompt: str) -> str:
    """Asks the user and returns their answer, without its newline."""
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


if __name__ == "__main__":
    name = ask("What is your name? ")
    print(f"Hello, {name or 'stranger'}!")
"#,
            r#"use std::io::{self, BufRead, Write};

/// Asks the user and returns their answer, without its newline.
fn ask(prompt: &str) -> io::Result<String> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().lock().read_line(&mut line)?;
    Ok(line.trim().to_string())
}

fn main() {
    let name = ask("What is your name? ").unwrap_or_default();
    let name = if name.is_empty() { "stranger" } else { name.as_str() };
    println!("Hello, {name}!");
}
"#,
            r#"#include <stdio.h>
#include <string.h>

/* Asks the user; writes their answer, without its newline, to `out`. */
static void ask(const char *prompt, char *out, size_t size) {
    printf("%s", prompt);
    fflush(stdout);
    if (fgets(out, (int)size, stdin) == NULL) {
        out[0] = '\0';
    }
    out[strcspn(out, "\r\n")] = '\0';
}

int main(void) {
    char name[100];
    ask("What is your name? ", name, sizeof name);
    printf("Hello, %s!\n", name[0] ? name : "stranger");
    return 0;
}
"#,
            r#"#include <iostream>
#include <string>

// Asks the user and returns their answer.
std::string ask(const std::string& prompt) {
    std::cout << prompt << std::flush;
    std::string line;
    std::getline(std::cin, line);
    return line;
}

int main() {
    std::string name = ask("What is your name? ");
    std::cout << "Hello, " << (name.empty() ? "stranger" : name) << "!\n";
    return 0;
}
"#,
            r#"import 'dart:io';

/// Asks the user and returns their answer.
String ask(String prompt) {
  stdout.write(prompt);
  return stdin.readLineSync()?.trim() ?? '';
}

void main() {
  final name = ask('What is your name? ');
  print('Hello, ${name.isEmpty ? 'stranger' : name}!');
}
"#,
        ],
    },
];
