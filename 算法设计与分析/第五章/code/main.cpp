#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main() {
    // 一行输入全部整数，不需要输入序列长度。
    std::string line;
    if (!std::getline(std::cin, line)) return 1;
    std::istringstream in(line);
    std::vector<int> a;
    for (int x; in >> x; ) a.push_back(x);
    if (a.empty()) return 1;

    long long current = 0, best = 0;
    std::size_t start = 0, left = 0, right = 0; // 最优区间 [left, right)
    for (std::size_t i = 0; i < a.size(); ++i) {
        // 负的前缀只会降低后续子段的和。
        if (current < 0) {
            current = 0;
            start = i;
        }
        current += a[i];
        // 有零时优先保留非空子段；全部为负时区间保持为空。
        if (current > best || (current == 0 && right == 0)) {
            best = current;
            left = start;
            right = i + 1;
        }
    }

    std::cout << best << '\n';
    if (right == 0) {
        std::cout << "0 0\n\n";
        return 0;
    }
    // 输出从 1 开始的左右端点，以及对应的连续子段。
    std::cout << left + 1 << ' ' << right << '\n';
    for (std::size_t i = left; i < right; ++i)
        std::cout << a[i] << (i + 1 == right ? '\n' : ' ');
    return 0;
}
