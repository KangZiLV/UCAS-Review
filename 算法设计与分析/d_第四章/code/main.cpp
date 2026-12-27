#include <iostream>
#include <string>
using namespace std;

int main() {
    string n;
    int s;

    cin >> n >> s;

    string st;  // 使用字符串模拟单调栈

    for (char c : n) {
        // 贪心删除前面较大的数字
        while (!st.empty() && s > 0 && st.back() > c) {
            st.pop_back();
            s--;
        }

        st.push_back(c);
    }

    // 如果仍有删除次数，从末尾删除
    while (s > 0 && !st.empty()) {
        st.pop_back();
        s--;
    }

    // 去除前导零
    size_t pos = st.find_first_not_of('0');

    if (pos == string::npos)
        cout << "0" << endl;
    else
        cout << st.substr(pos) << endl;

    return 0;
}