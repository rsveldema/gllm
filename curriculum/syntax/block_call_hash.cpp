#include <cstddef>
#include <string_view>
#include <vector>

std::size_t hashBlockCalls(const std::vector<std::string_view>& calls) {
  std::size_t hash = 0;
  for (auto call : calls) {
    for (unsigned char byte : call) {
      hash = hash * 31 + byte;
    }
    hash = hash * 31 + 1;
  }
  return hash;
}
