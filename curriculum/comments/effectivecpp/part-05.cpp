/*
* Key Idea:
*
* Member function templates cannot be disabled by hiding them
* into private scope because it's a different access level.
*
* Deleted functions can be outside the class (in namespace scope).
*/
class Widget {
public:
// ...
template<typename T>
void processPointer(T* ptr)
{ }
private:
// template<> // error!
// void processPointer<void>(void*);
};
template<>
// still
void Widget::processPointer<void>(void*) = delete;
// public,
// but
// deleted
/*
* Key Idea:
*
* Deleted functions can be used to disable template instantiations.
* You can't do this using private member functions.
*/
template<typename T>
void processPointer(T* ptr) {};
template<>
void processPointer<void>(void*) = delete;
template<>
void processPointer<char>(char*) = delete;
template<>
void processPointer<const void>(const void*) = delete;
template<>
void processPointer<const char>(const char*) = delete;
class override {};
class Base {
public:
virtual ::override override(::override);
// override takes
// and returns an
};
// ::override
class Derived: public Base {
public:
::override override(::override) override;
// an override
};
// of above :-)
/*
* Key idea:
* The keyword override is reserved, but only in certain contexts. It has a
* reserved meaning only when it occurs at the end of a member function
* declaration. That means that if you have legacy code that already uses the
* name override, you don't need to change it for C++11.
*/
class Warning {
// potential legacy class from C++98
public:
void override();
// legal in both C++98 and C++11
// (with the same meaning)
};
/*
* Key idea:
*
* Virtual function overriding is what makes it possible to invoke a derived
* class function through a base class interface.
*/
#include <iostream>
#include <memory>
class Base {
public:
virtual void doWork() {
// base class virtual function
std::cout << "Base::doWork()" << std::endl;
}
};
class Derived : public Base {
public:
virtual void doWork() {
// overrides Base::doWork
std::cout << "Derived::doWork()" << std::endl;
// ("virtual" is optional
}
// here")
};
int main(){
std::unique_ptr<Base> upb =
// create base class pointer
std::make_unique<Derived>();
// to derived class object;
// see Item 21 for info on
// ... // std::make_unique
upb->doWork();
// call doWork through base
// class ptr; derived class
// function is invoked
}
/*
* Key idea:
*
* The need for reference-qualified member functions is not common, but it can
* arise.
*/
#include <vector>
class Widget {
public:
using DataType = std::vector<double>;
// see Item 9 for
// info on "using"
DataType& data() { return values; }
private:
DataType values;
};
Widget makeWidget(){
Widget w;
return w;
}
int main(){
Widget w;
auto vals1 = w.data();
// copy w.values into vals1
auto vals2 = makeWidget().data();
// copy values inside the
// Widget into vals2
}
/*
* Key idea
*
* The need for reference-qualified member functions is not common, but it can arise.
*/
#include <utility>
#include <vector>
class Widget {
public:
using DataType = std::vector<double>;
// see Item 9 for
// info on "using"
DataType& data() &
// for lvalue Widgets,
{ return values; }
// return lvalue
DataType&& data() &&
// for rvalue Widgets,
{ return std::move(values); }
// return rvalue
private:
DataType values;
};
Widget makeWidget(){
Widget w;
return w;
}
int main(){
Widget w;
auto vals1 = w.data();
// calls lvalue overload for
// Widget::data, copy-
// constructs vals1
auto vals2 = makeWidget().data();
// calls rvalue overload for
// Widget::data, move-
// constructs vals2
}
/*
* Key idea:
*
* Member function reference qualifiers are one of C++11's less-publicized
* features and make it possible to limit use of a member function to lvalues
* only or to rvalues only.
*/
#include <iostream>
class Widget {
public:
void doWork() & {
// this version of doWork applies only
std::cout << "doWork() &" << std::endl;
// when *this is an lvalue
}
void doWork() && {
// this version of doWork applies only
std::cout << "doWork() &&" << std::endl;
// when *this is an rvalue
}
};
Widget makeWidget()
// factory function (returns rvalue){
Widget w;
return w;
}
int main(){
Widget w;
// normal object (an lvalue)
w.doWork();
// calls Widget::doWork for lvalues
// (i.e., Widget::doWork &)
makeWidget().doWork();
// calls Widget::doWork for rvalues
// (i.e., Widget::doWork &&)
}
/*
* Key idea:
*
* The following code is completely legal and, at first sight, looks
* reasonable, but it contains no virtual function overrides - not a single
* derived class function that is tied to a base class function.
*/
class Base {
public:
virtual void mf1() const;
virtual void mf2(int x);
virtual void mf3() &;
void mf4() const;
};
class Derived: public Base {
public:
virtual void mf1();
virtual void mf2(unsigned int x);
virtual void mf3() &&;
void mf4() const;
};
/*
* Key idea:
*
* This the code-example that uses override and is correct.
*/
class Base {
public:
virtual void mf1() const;
virtual void mf2(int x);
virtual void mf3() &;
virtual void mf4() const;
};
class Derived: public Base {
public:
virtual void mf1() const override;
virtual void mf2(int x) override;
virtual void mf3() & override;
void mf4() const override;
// adding "virtual" is OK,
};
// but not necessary
/*
* Key idea:
*
* The below code won't compile, but, when written this way, compilers will
* kvetch about all the overriding-related problems.
*/
class Base {
public:
virtual void mf1() const;
virtual void mf2(int x);
virtual void mf3() &;
void mf4() const;
};
// Uncomment this, compile and see the compiler errors.
//class Derived: public Base {
//public:
// virtual void mf1() override;
// virtual void mf2(unsigned int x) override;
// virtual void mf3() && override;
// void mf4() const override;
//};
/*
* Key idea:
*
* In C++11, const_iterators are both easy to get and easy to use.
*/
#include <algorithm>
#include <vector>
int main(){
std::vector<int> values;
// as before
auto it =
// use cbegin
std::find(values.cbegin(), values.cend(), 1983);
// and cend
values.insert(it, 1998);
}
/*
* Key idea:
*
* About the only situation in which C++11's support for const_iterators comes
* up a bit short is when you want to write maximally generic library code.
*
* This works fine in C++14, but, sadly, not in C++11.
*/
#include <algorithm>
#include <iterator>
#include <vector>
template<typename C, typename V>
void findAndInsert(C& container,
// in container, find
const V& targetVal,
// first occurrence
const V& insertVal)
// of targetVal, then{
// insert insertVal
using std::cbegin;
// there
using std::cend;
auto it = std::find(cbegin(container),
// non-member cbegin
cend(container),
// non-member cend
targetVal);
container.insert(it, insertVal);
}
int main(){
std::vector<int> values;
// as before
findAndInsert(values, 1983, 1998);
}
/*
* Key idea:
*
* const_iterators were so much trouble in C++98.
*/
#include <algorithm>
#include <vector>
int main(){
std::vector<int> values;
// Approach 1: using iterators in C++98
std::vector<int>::iterator it =
std::find(values.begin(), values.end(), 1983);
values.insert(it, 1998);
// Approach 2: using const_iterators in C++98
typedef std::vector<int>::iterator IterT;
// type-
typedef std::vector<int>::const_iterator ConstIterT;
// defs
ConstIterT ci =
std::find(static_cast<ConstIterT>(values.begin()),
// cast
static_cast<ConstIterT>(values.end()),
// cast
1983);
//values.insert(static_cast<IterT>(ci), 1998); // may not
// compile; see
// below
}
/*
* Key idea
*
* TODO
*/
#include <vector>
class Widget {};
int main(){
std::vector<Widget> vw;
// ...
Widget w;
// ... // work with w
vw.push_back(w);
// add w to vw
// ...
}
/*
* Key idea
*
* Compilers typically offer no help in identifying inconsistencies between
* function implementations and their exception specifications.
*/
void setup() {};
void cleanup() {};
void doWork() noexcept{
setup();
// set up work to be done
// ... // do the actual work
cleanup();
// perform cleanup actions
}
int main(){
doWork();
}
/*
* Key idea:
*
* There is an additional incentive to apply noexcept to functions that won't
* produce exceptions: it permits compilers to generate better object code.
*/
#include <stdexcept>
#include <string>
int f(int x) throw();
// C++98 approach: f emits no
// exceptions
int f(int x) noexcept;
// C++11 approach: f emits no
// exceptions
int f(int x) noexcept
// C++98 version would use "throw()"{
if (x > 0) return x * x - 42;
// if x > 0 ...
throw std::invalid_argument(
// else throw!
"Invalid value for x: " + std::to_string(x)
);
}
/*
* Key ideas:
*
* - The constexpr in front of pow doesn't say that pow returns a const value,
* it says that if base and exp are compile-time constants, pow's result may
* be used as a compile-time constant. If base and/or exp are not
* compile-time constants, pow's result will be computed at runtime.
*
* - In C++11, constexpr functions may contain no more than a single
* executable statement: a return.
*/
#include <array>
int readFromDB(const char* s){
return 1;
}
constexpr
// pow's a constexpr func
int pow(int base, int exp) noexcept
// that never throws{
return (exp == 0 ? 1 : base * pow(base, exp - 1));
}
int main(){
// compile-time-compute the size of a std::array:
constexpr auto numConds = 5;
// # of conditions
std::array<int, pow(3, numConds)> results;
// results has
// 3^{numConds}
// elements
// runtime context:
auto base = readFromDB("base");
// get these values
auto exp = readFromDB("exponent");
// at runtime
auto baseToExp = pow(base, exp);
// call pow function
// at runtime
}
/*
* Key idea:
*
* - In C++14, the restrictions on constexpr functions are substantially
* looser.
*/
#include <array>
int readFromDB(const char* s){
return 1;
}
constexpr int pow(int base, int exp)
// C++14{
auto result = 1;
for (int i = 0; i < exp; ++i) result *= base;
return result;
}
int main(){
// compile-time-compute the size of a std::array:
constexpr auto numConds = 5;
// # of conditions
std::array<int, pow(3, numConds)> results;
// results has
// 3^{numConds}
// elements
// runtime context:
auto base = readFromDB("base");
// get these values
auto exp = readFromDB("exponent");
// at runtime
auto baseToExp = pow(base, exp);
// call pow function
// at runtime
}
/*
* Key idea:
*
* - The Point constructor can be declared constexpr, because if the arguments
* passed to it are known during compilation, the value of the data memberss
* of the constructed Point can also be known during compilation. Points so
* initialized could thus be constexpr.
*
* - The getters xValue and yValue can be constexpr, because if they're
* invoked on a Point object with a value known during compilation (e.g. a
* constexpr Point object), the values of the data members x and y can be
* known during compilation. That makes it possible to write constexpr
* functions that call Point's getters and to initialize constexpr objects
* with the results of such functions.
*/
#include "Point_cpp11.h"
constexpr Point
midpoint(const Point& p1, const Point& p2) noexcept{
return { (p1.xValue() + p2.xValue()) / 2,
// call constexpr
(p1.yValue() + p2.yValue()) / 2 };
// member funcs
}
int main(){
constexpr Point p1(9.4, 27.7);
// fine, "runs" constexpr
// ctor during compilation
constexpr Point p2(28.8, 5.3);
// also fine
constexpr auto mid = midpoint(p1, p2);
// init constexpr
// object w/result of
// constexpr function
}
