#include <cstddef>

enum class Register { RBX, R12 };

struct Block {
  std::size_t directCalls;
  std::size_t indirectCalls;
};

std::size_t hashBlockCalls(Block block) {
  return block.directCalls * 31 + block.indirectCalls;
}

Register pickRegister(Block block) {
  const Register ClassicReg = Register::RBX;
  const Register ExtReg = Register::R12;
  const auto Candidate = hashBlockCalls(block);
  return Candidate % 2 == 0 ? ClassicReg : ExtReg;
}
