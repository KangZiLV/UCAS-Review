#include <algorithm>
#include <array>
#include <iostream>
#include <string_view>
#include <vector>
using namespace std;

struct Step {
    int a, b, value;
    char op;
};

// 每次合并两个数，把结果放在下一层的第 0 位。
bool solve(const vector<int>& nums, array<Step, 3>& path, bool chainOnly) {
    if (nums.size() == 1) return nums[0] == 24;
    const int n = static_cast<int>(nums.size());
    for (int i = 0; i < n - 1; ++i) {
        // 连续运算时，第一步之后必须使用上一层生成的结果。
        if (chainOnly && n < 4 && i != 0) break;
        for (int j = i + 1; j < n; ++j) {
            int a = max(nums[i], nums[j]);
            int b = min(nums[i], nums[j]);
            vector<int> next(1);
            for (int k = 0; k < n; ++k)
                if (k != i && k != j) next.push_back(nums[k]);

            for (char op : {'+', '-', '*', '/'}) {
                int value;
                switch (op) {
                    case '+': value = a + b; break;
                    case '-': value = a - b; break;
                    case '*': value = a * b; break;
                    default:
                        if (b == 0 || a % b != 0) continue;
                        value = a / b;
                }
                next[0] = value;
                path[4 - n] = {a, b, value, op};
                if (solve(next, path, chainOnly)) return true;
            }
        }
    }
    return false;
}

int main(int argc, char* argv[]) {
    vector<int> nums(4);
    for (int& x : nums)
        if (!(cin >> x) || x < 1 || x > 9) return 1;

    array<Step, 3> path{};
    // 默认按课件连续运算。可选 --grouped 允许两组分别计算。
    const bool grouped = argc > 1 && string_view(argv[1]) == "--grouped";
    if (solve(nums, path, true) || (grouped && solve(nums, path, false))) {
        for (const auto& step : path)
            cout << step.a << step.op << step.b << '=' << step.value << '\n';
    } else {
        cout << "No answer!\n";
    }
}

