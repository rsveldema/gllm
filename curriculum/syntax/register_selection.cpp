enum class Register { RBX, R12, R13 };

struct Candidate {
  Register reg;
  unsigned cost;
};

Register chooseRegister(Candidate ClassicReg, Candidate ExtReg) {
  if (ClassicReg.cost < ExtReg.cost) {
    return ClassicReg.reg;
  }
  return ExtReg.reg;
}

Register chooseDefault(unsigned cost) {
  return chooseRegister({Register::RBX, cost}, {Register::R12, 4});
}
