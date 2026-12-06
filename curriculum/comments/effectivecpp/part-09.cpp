/*
* Key idea:
*
* TODO
*/
#include <type_traits>
#include <utility>
class Person {
public:
template<
typename T,
typename = typename std::enable_if<
!std::is_same<Person,
typename std::decay<T>::type
>::value
>::type
>
explicit Person(T&& n);
};
class SpecialPerson: public Person {
public:
SpecialPerson(const SpecialPerson& rhs)
// copy ctor; calls
: Person(rhs)
// base class{
/* ... */ } // forwarding ctor!
SpecialPerson(SpecialPerson&& rhs)
// move ctor; calls
: Person(std::move(rhs))
// base class{
/* ... */ } // forwarding ctor!
};
/*
* Key idea:
*
* TODO
*/
#include <type_traits>
class Person {
public:
template<
typename T,
typename = typename std::enable_if<
!std::is_base_of<Person,
typename std::decay<T>::type
>::value
>::type
>
explicit Person(T&& n);
// ...
};
/*
* Key idea:
*
* If we're using C++14, we can employ alias templates for std::enable_if and
* std::decay to get rid of the "typename" and "::type" cruft.
*/
#include <type_traits>
class Person {
// C++14
public:
template<
typename T,
typename = std::enable_if_t<
// less code here
!std::is_base_of<Person,
std::decay_t<T>
// and here
>::value
>
// and here
>
explicit Person(T&& n);
// ...
};
/*
* Key idea:
*
* TODO
*/
#include <string>
#include <type_traits>
std::string nameFromIdx(int idx)
// as in Item 26{
return std::string("Bart");
}
class Person {
public:
template<
typename T,
typename = std::enable_if_t<
!std::is_base_of<Person, std::decay_t<T>>::value
&&
!std::is_integral<std::remove_reference_t<T>>::value
>
>
explicit Person(T&& n)
// ctor for std::strings and
: name(std::forward<T>(n))
// args convertible to{
/* ... */ } // std::strings
explicit Person(int idx)
// ctor for integral args
: name(nameFromIdx(idx)){
/* ... */ }
// ... // copy and move ctors, etc.
private:
std::string name;
};
/*
* Key idea:
*
* TODO
*/
#include <string>
#include <type_traits>
std::string nameFromIdx(int idx)
// as in Item 26{
return std::string("Bart");
}
class Person {
public:
template<
// as before
typename T,
typename = std::enable_if_t<
!std::is_base_of<Person, std::decay_t<T>>::value
&&
!std::is_integral<std::remove_reference_t<T>>::value
>
>
explicit Person(T&& n)
: name(std::forward<T>(n)){
// assert that a std::string can be created from a T object
static_assert(
std::is_constructible<std::string, T>::value,
"Parameter n can't be used to construct a std::string"
);
// ... // the usual ctor work goes here
}
explicit Person(int idx)
// remainder of Person class (as before)
: name(nameFromIdx(idx)){
/* ... */ }
// ...
private:
std::string name;
};
/*
* Key idea:
*
* TODO
*
*/
#include <chrono>
#include <iostream>
#include <set>
std::multiset<std::string> names;
// global data structure
void log(const std::chrono::system_clock::time_point& t, const char* s){
std::cout << "Making log entry" << std::endl;
}
template<typename T>
// make log entry and add
void logAndAdd(T&& name)
// name to data structure{
auto now = std::chrono::system_clock::now();
log(now, "logAndAdd");
names.emplace(std::forward<T>(name));
}
/*
* Key idea:
*
* Tag dispatching permits us to combine universal references and overloading.
*
*/
#include <chrono>
#include <iostream>
#include <set>
#include <utility>
#include <type_traits>
std::multiset<std::string> names;
// global data structure
std::string nameFromIdx(int idx)
// as in Item 26{
return std::string("Bart");
}
void log(const std::chrono::system_clock::time_point& t, const char* s){
std::cout << "Making log entry" << std::endl;
}
template<typename T>
// non-integral
void logAndAddImpl(T&& name, std::false_type)
// argument:{
// add it to
auto now = std::chrono::system_clock::now();
// global data
log(now, "logAndAdd");
// structure
names.emplace(std::forward<T>(name));
}
template<typename T>
void logAndAdd(T&& name){
// This is not quite correct and will fail if T is an lvalue ref.
//logAndAddImpl(std::forward<T>(name),
// std::is_integral<T>()); // not quite correct
// This is correct, because we remove references.
logAndAddImpl(
std::forward<T>(name),
std::is_integral<typename std::remove_reference<T>::type>()
);
}
void logAndAddImpl(int idx, std::true_type)
// integral{
// argument: look
logAndAdd(nameFromIdx(idx));
// up name and
}
// call logAndAdd
// with it
/*
* Key ideas:
*
* - When an lvalue is passed as an argument to func, T is deduced to be an
* lvalue reference. When an rvalue is passed, T is deduced to be a
* non-reference.
*
* - Reference collapsing occurs in four contexts. The first and most common
* is template instantiation. The second is type generation for auto
* variables.
*/
#include "reference_collapsing_contexts01.h"
int main(){
Widget w;
// a variable (an lvalue)
func(w);
// call func with lvalue; T deduced
// to be Widget&
func(widgetFactory());
// call func with rvalue; T deduced
// to be Widget
auto&& w1 = w;
auto&& w2 = widgetFactory();
}
/*
* Key idea:
*
* The third context in which reference collapsing occurs is the generation
* and use of typedefs and alias declarations. If, during creation or
* evaluation of a typedef, references to references arise, reference
* collapsing intervenes to eliminate them.
*/
#include "reference_collapsing_contexts02.h"
int main(){
Widget<int&> w;
}
/*
* Key idea:
*
* References to references are illegal in C++.
*/
int main(){
int x;
//auto& & rx = x; // error! can't declare reference to reference
}
/*
* Key idea:
*
* Even types with explicit move support may not benefit as much as you'd
* hope. All containers in the standard C++11 library support moving, for
* example, but it would be a mistake to assume that moving all containers is
* cheap. For some containers, this is because there's no truly cheap way to
* move their contents. For others, it's because the truly cheap move
* operations the containers offer come with caveats the container elements
* can't satisfy.
*
* TODO: time this.
*/
#include <array>
#include <vector>
class Widget {};
int main(){
std::vector<Widget> vw1;
// ... // put data into vw1
auto vw2 = std::move(vw1);
// move vw1 into vw2. Runs in
// constant time. Only ptrs
// in vw1 and vw2 are modified
std::array<Widget, 10000> aw1;
// ... // put data into aw1
auto aw2 = std::move(aw1);
// move aw1 into aw2. Runs in
// linear time. All elements in
// aw1 are moved into aw2.
}
/*
* Key idea:
*
* A failure case for perfect forwarding is when a bitfield is used as a
* function argument.
*
* The key to passing a bitfield into a perfect-forwarding function, is to
* take advantage of the fact that the forwarded-to function will always
* receive a copy of the bitfield's value. You can thus make a copy yourself
* and call the forwarding function with the copy.
*/
#include <cstdint>
#include <utility>
struct IPv4Header {
std::uint32_t version:4,
IHL:4,
DSCP:6,
ECN:2,
totalLength:16;
// ...
};
void f(std::size_t sz) {}
// function to call
template<typename T>
void fwd(T&& param)
// accept any argument{
f(std::forward<T>(param));
// forward it to f
}
int main(){
IPv4Header h;
// ...
f(h.totalLength);
// fine
//fwd(h.totalLength); // error!
// copy bitfield value; see Item 6 for info on init. form
auto length = static_cast<std::uint16_t>(h.totalLength);
fwd(length);
// forward the copy
}
/*
* Key idea:
*
* The use of a braced initializer is a perfect forwarding failure case.
* However, there is a workaround by declaring a local variable using auto,
* and then passing the local variable to the forwarding function.
*/
#include <iostream>
#include <utility>
#include <vector>
void f(const std::vector<int>& v) {
std::cout << "f(const std::vector<int>&)" << std::endl;
}
template<typename T>
void fwd(T&& param)
// accept any argument{
f(std::forward<T>(param));
// forward it to f
}
template<typename... Ts>
void fwd(Ts&&... param)
// accept any arguments{
f(std::forward<Ts>(param)...);
// forward them to f
}
int main(){
f({1, 2, 3});
// fine, "{1, 2, 3}" implicitly
// converted to std::vector<int>
//fwd({1, 2, 3}); // error! doesn't compile
auto il = {1, 2, 3};
// il's type deduced to be
// std::initializer_list<int>
fwd(il);
// fine, perfect-forwards il to f
}
/*
* Key idea:
*
*/
#include <cstddef>
#include <iostream>
#include <vector>
void f(std::size_t val) {
std::cout << "f(std::size_t val)" << std::endl;
}
template<typename T>
void fwd(T&& param)
// accept any argument{
f(std::forward<T>(param));
// forward it to f
}
class Widget {
public:
static const std::size_t MinVals = 28;
// MinVals' declaration
// ...
};
const std::size_t Widget::MinVals;
// in Widget's .cpp file
// ... // no defn. for MinVals
int main(){
std::vector<int> widgetData;
widgetData.reserve(Widget::MinVals);
// use of MinVals
f(Widget::MinVals);
// fine, treated as "f(28)"
//fwd(Widget::MinVals); // error! shouldn't link
}
/*
* Key idea:
*
* Neither 0 or NULL can be perfect-forwarded as a null pointer. The fix is
* easy, however: pass nullptr instead of 0 or NULL
*/
#include <iostream>
#include <memory>
#include <utility>
class Widget {};
//void f(Widget *pw) {
// std::cout << "f(Widget *)" << std::endl;
//}
void f(std::unique_ptr<Widget> pw) {
std::cout << "f(std::unique_ptr<Widget>)" << std::endl;
}
template<typename T>
void fwd(T&& param)
// accept any argument{
f(std::forward<T>(param));
// forward it to f
}
template<typename... Ts>
void fwd(Ts&&... param)
// accept any arguments{
f(std::forward<Ts>(param)...);
// forward them to f
}
int main(){
f(0);
// fine, passes null pointer
f(NULL);
// also fine, also passes null pointer
f(nullptr);
//fwd(0); // error!
//fwd(NULL); // also error!
fwd(nullptr);
}
/*
* Key idea:
*
* - Overloaded function names and template names are a perfect forwarding
* failure case.
*
* - The way to get a perfect-forwarding function like fwd to accept an
* overloaded function name is to manually specify the overload or
* instantiation you want to have forwarded.
*/
#include <utility>
//void f(int (*pf)(int)); // pf = "processing function"
void f(int pf(int)) {}
// declares same f as above
int processVal(int value) { return 1; }
int processVal(int value, int priority) { return 1; }
template<typename T>
T workOnVal(T param)
// template for processing values{
T x;
return x;
}
template<typename T>
void fwd(T&& param)
// accept any argument{
f(std::forward<T>(param));
// forward it to f
}
int main(){
f(processVal);
// fine
//fwd(processVal); // error! which processVal?
//fwd(workOnVal); // error! which workOnVal
// instantiation?
using ProcessFuncType =
// make typedef;
int (*)(int);
// see Item 9
ProcessFuncType processValPtr = processVal;
// specify needed
// signature for
// processVal
fwd(processValPtr);
// fine
fwd(static_cast<ProcessFuncType>(workOnVal));
// also fine
}
#include "Widget.h"
#include "utils.h"
void Widget::addFilter() const{
// default by-value capture
filters.emplace_back(
[=](int value) { return value % divisor == 0; }
);
//filters.emplace_back( // error!
// [](int value) { return value % divisor == 0; } // divisor
//); // not
// // available
//filters.emplace_back(
// [divisor](int value) // error! no local
// { return value % divisor == 0; } // divisor to capture
//);
/* version 1: compilers treat the version with a default by-value capture like
this: */
auto currentObjectPtr = this;
filters.emplace_back(
[currentObjectPtr](int value)
{ return value % currentObjectPtr->divisor == 0; }
);
/* version 1 end */
/* version 2: make a local copy of the data member you want to capture */
auto divisorCopy = divisor;
// copy data member
// variant 1: capture the local copy
filters.emplace_back(
[divisorCopy](int value)
// capture the copy
{ return value % divisorCopy == 0; }
// use the copy
);
// variant 2: default by-value capture
filters.emplace_back(
[=](int value)
// capture the copy
{ return value % divisorCopy == 0; }
// use the copy
);
// variant 3: use generalized lambda captures
filters.emplace_back(
// C++14 only:
[divisor = divisor](int value)
// copy divisor to closure
{ return value % divisor == 0; }
// use the copy
);
/* version 2 end */
}
