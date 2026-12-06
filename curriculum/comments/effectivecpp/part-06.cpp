/*
* Key idea:
*
* In C++14, Point's setters can be constexpr, making it possible
* to write the reflection function and have client code as given
* in the last statement of the main() function below.
*/
#include "Point_cpp14.h"
constexpr Point
midpoint(const Point& p1, const Point& p2) noexcept{
return { (p1.xValue() + p2.xValue()) / 2,
// call constexpr
(p1.yValue() + p2.yValue()) / 2 };
// member funcs
}
// return reflection of p with respect to the origin (C++14)
constexpr Point reflection(const Point& p) noexcept{
Point result;
// creat non-const Point
result.setX(-p.xValue());
// set its x and y values
result.setY(-p.yValue());
return result;
// return copy of it
}
int main(){
constexpr Point p1(9.4, 27.7);
// as above
constexpr Point p2(28.8, 5.3);
// also fine
constexpr auto mid = midpoint(p1, p2);
constexpr auto reflectedMid =
// reflectedMid's value is
reflection(mid);
// (-19.1 -16.5) and known
// during compilation
}
/*
* Key ideas:
*
* - integral values that are constant and known during compilation can be
* used in contexts where C++ requires an integral constant expression. Such
* contexts include specification of array sizes, integral template arguments
* (including lengths of std::array objects), enumerator values, alignment
* specifiers, and more. If you want to use a variable for these kind of
* things, you certainly want to declare it constexpr, because then compilers
* will ensure that it has compile-time value.
*
* - const doesn't offer the same guarantee as constexpr, because const
* objects need not be initialized with values known during compilation.
*/
#include <array>
int main(){
int sz;
// non constexpr variable
//constexpr auto arraysize1 = sz; // error! sz's value not
// known at compilation
//std::array<int, sz> data1; // error! same problem
constexpr auto arraySize2 = 10;
// fine, 10 is a
// compile-time constant
std::array<int, arraySize2> data2;
// fine, arraySize2
// is constexpr
const auto arraySize = sz;
// fine, arraySize is
// const copy of sz
//std::array<int, arraySize> data; // error! arraySize's value
// not known at compilation
}
/*
* Key idea:
*
* In some situations, a mutex is overkill. For example, if all you're doing
* is counting how many times a member function is called, a std::atomic
* counter will often be a less expensive way to go.
*/
#include <atomic>
#include <cmath>
class Point {
// 2D point
public:
double distanceFromOrigin() const noexcept
// see Item 14{
// for noexcept
++callCount;
// atomic increment
return std::sqrt((x*x)+(y*y));
}
private:
mutable std::atomic<unsigned> callCount{ 0 };
double x, y;
};
#include "Widget1.h"
//#include "Widget2.h"
//#include "Widget3.h"
int main(){
Widget w;
w.magicValue();
}
/*
* Key idea:
*
* Inside roots, one or both of these threads might try to modify the data
* members rootsAreValid and rootVals. That means that this code could have
* different threads reading and writing the same memory without
* synchronization, and that's the definition of a data race. This code has
* undefined behavior.
*/
#include <thread>
#include "Polynomial2.h"
Polynomial p;
void func1(){
/* Thread 1 */
auto rootsOfP = p.roots();
}
void func2(){
/* Thread 2 */
auto valsGivingZero = p.roots();
}
int main(){
std::thread t1(func1);
std::thread t2(func2);
t1.join();
t2.join();
}
/*
* Key idea:
*
* Unless a class inherits a destructor that's already virtual, the only way
* to make a destructor virtual is to explicitly declare it that way. Often,
* the default implementation would be correct, and "=default" is a good way
* to express that.
* However, a user-declared destructor suppresses generation of the move operations, so
* if movability is to be supported, "=default" often finds a second
* application.
* Declaring the move operations disables the copy operations, so if
* copyability is also desired, one more round of "=default" does the job.
*/
class Base {
public
virtual ~Base() = default;
// make dtor virtual
Base(Base&&) = default;
// support moving
Base& operator=(Base&&) = default;
Base(const Base&) = default;
// support copying
Base& operator=(const Base&) = default;
};
/*
* Key idea:
*
* Assuming that the class declares no copy operations, no move operations,
* and no destructor, compilers will automatically generate these functions if
* they are used.
*/
#include <map>
#include <string>
class StringTable {
public:
StringTable() {}
// ... // functions for insertion, erasure, lookup,
// etc., but no copy/move/dtor functionality
private:
std::map<int, std::string> values;
};
/*
* Key idea:
*
* Suppose it's decided that logging the default construction and destruction
* of such objects would be useful, and you add a destructor. Then declaring
* a destructor has a potentially significant side effect: it prevents the
* move operations from being generated. However, creation of the class's
* copy operations is unaffected. This can lead to a significant performance problem!
*/
#include <map>
#include <string>
void makeLogEntry(std::string s) {}
class StringTable {
public:
StringTable()
{ makeLogEntry("Creating StringTable object"); }
// added
~StringTable()
// also
{ makeLogEntry("Destroying StringTable object"); }
// added
// ... // other funcs as before
private:
std::map<int, std::string> values;
// as before
};
/*
* Key idea:
*
* As of C++11, the special member functions club has two more inductees: the
* move constructor and the move assignment operator. Their signatures are
* given here.
*/
class Widget {
public:
// ...
Widget(Widget&& rhs);
// move constructor
Widget& operator=(Widget&& rhs);
// move assignment operator
// ...
};
/*
* Key idea:
*
* C++11 deprecates the automatic generation of copy operations for classes
* declaring copy operations or a destructor. This means that if you have
* code that depends on the generation of copy operations in classes declaring
* a destructor or one of the copy operations, you should consider upgrading
* these classes to eliminate the dependence. C++11's "=default" lets you say
* that explicitly.
*/
class Widget {
public:
// ...
~Widget();
// user-declared dtor
// ... // default copy-ctor
Widget(const Widget&) = default;
// behavior is OK
Widget&
// default copy-assign
operator=(const Widget&) = default;
// behavior is OK
// ...
};
/*
* Key idea:
*
* There's nothing in the rules about the existence of a member function
* template preventing compilers from generating the special member functions.
*
* In the below case, compilers will still generate copy and move operations
* for Widget (assuming the usual conditions governing their generation are
* fulfilled), even though these templates could be instantiated to produce
* the signatures for the copy constructor and copy assignment operator. (That
* would be the case when T is Widget.)
*/
class Widget {
public:
// ...
template<typename T>
// construct Widget
Widget(const T& rhs);
// from anything
template<typename T>
// assign Widget
Widget& operator=(const T& rhs);
// from anything
// ...
};
// TODO: finish this! 
#include "investment.h"
#include "utils.h"
#include <memory>
auto delInvmt1 = [](Investment* pInvestment)
// custom{
// deleter
makeLogEntry(pInvestment);
// as
delete pInvestment;
// stateless
};
// lambda
template<typename... Ts>
// return type
std::unique_ptr<Investment, decltype(delInvmt1)>
// has size of
makeInvestment(Ts&&... args);
// Investment*
void delInvmt2(Investment* pInvestment)
// custom{
// deleter
makeLogEntry(pInvestment);
// as function
delete pInvestment;
}
template<typename... Ts>
// return type is
std::unique_ptr<Investment,
// sizeof Investment*
void (*)(Investment*)>
// plus at least size
makeInvestment(Ts&&... args);
// of function pointer!
#include "investment.h"
#include "utils.h"
#include <memory>
auto delInvmt = [](Investment* pInvestment)
// custom{
// deleter
makeLogEntry(pInvestment);
// (a lambda
delete pInvestment;
// expression)
};
// Variant 1
//template<typename... Ts> // return std::unique_ptr
//std::unique_ptr<Investment> // to an object created
// makeInvestment(Ts&&... args); // from the given args
// Variant 2
template<typename... Ts>
// revised
std::unique_ptr<Investment, decltype(delInvmt)>
// return type
makeInvestment(Ts&&... args){
std::unique_ptr<Investment, decltype(delInvmt)>
// ptr to be
pInv(nullptr, delInvmt);
// returned
if ( needStock ){
pInv.reset(new Stock(std::forward<Ts>(args)...));
}
else if ( needBond ){
pInv.reset(new Bond(std::forward<Ts>(args)...));
}
else if ( needRealEstate ){
pInv.reset(new RealEstate(std::forward<Ts>(args)...));
}
return pInv;
}
int main (){
// ...
auto pInvestment =
// pInvestment is of type
makeInvestment(
/* arguments */ ); // std::unique_ptr<Investment>
// ...
std::shared_ptr<Investment> sp =
// converts std::unique_ptr
makeInvestment(
/* arguments */ ); // to std::shared_ptr
}
// destroy *pInvestment
/*
* Key idea:
*
* In C++14, the existence of function return type deduction (see Item 3)
* means that makeInvestment could be implemented in a simpler and more
* encapsulated fashion.
*/
#include "investment.h"
#include "utils.h"
#include <memory>
template<typename... Ts>
auto makeInvestment(Ts&&... args)
// C++14{
auto delInvmt = [](Investment* pInvestment)
// this is now{
// inside
makeLogEntry(pInvestment);
// make-
delete pInvestment;
// Investment
};
std::unique_ptr<Investment, decltype(delInvmt)>
// as
pInv(nullptr, delInvmt);
// before
if ( needStock )
// as before{
pInv.reset(new Stock(std::forward<Ts>(args)...));
}
else if ( needBond )
// as before{
pInv.reset(new Bond(std::forward<Ts>(args)...));
}
else if ( needRealEstate )
// as before{
pInv.reset(new RealEstate(std::forward<Ts>(args)...));
}
return pInv;
// as before
}
int main (){
// ...
auto pInvestment =
// pInvestment is of type
makeInvestment(
/* arguments */ ); // std::unique_ptr<Investment>
// ...
std::shared_ptr<Investment> sp =
// converts std::unique_ptr
makeInvestment(
/* arguments */ ); // to std::shared_ptr
}
// destroy *pInvestment
#include <memory>
#include <vector>
class Widget {
public:
void process();
};
std::vector<std::shared_ptr<Widget>> processedWidgets;
void Widget::process(){
// ... // process the widget
processedWidgets.emplace_back(this);
// add it to list of
}
// processed Widgets;
// this is wrong!
#include <memory>
#include <vector>
class Widget : public std::enable_shared_from_this<Widget> {
public:
void process();
};
std::vector<std::shared_ptr<Widget>> processedWidgets;
void Widget::process(){
// as before, process the Widget
// ...
// add std::shared_ptr to current object to processedWidgets
processedWidgets.emplace_back(shared_from_this());
}
/*
* Key ideas:
*
* 1) For std::unique_ptr, the type of the deleter is part of the type of the
* smart pointer. For std::shared_ptr, it's not.
*
* 2) The std::shared_ptr design is more flexible.
*
* 3) Constructing more than one std::shared_ptr from a single
* raw pointer results in undefined behavior.
*/
#include <iostream>
#include <memory>
#include <vector>
class Widget {
public:
Widget() { std::cout << "Widget(" << this << ")" << std::endl; }
~Widget() { std::cout << "~Widget(" << this << ")" << std::endl; }
};
void makeLogentry(Widget *pw) { std::cout << "Log entry for " << pw << "." << std::endl; }
auto loggingDel = [](Widget *pw)
// custom deleter{
// (as in Item 19)
makeLogentry(pw);
delete pw;
};
int main(){
/* For std::unique_ptr, the type of the deleter is part of the type of the
* smart pointer. For std::shared_ptr, it's not.
*/
std::cout << "Part 1: deleter type being part or not" << std::endl;
std::unique_ptr<
// deleter type is
Widget, decltype(loggingDel)
// part of ptr type
> upw(new Widget, loggingDel);
std::shared_ptr<Widget>
// deleter type is not
spw(new Widget, loggingDel);
// part of ptr type
/* The std::shared_ptr design is more flexible: the type of the custom deleter
* is not part of the shared_ptr type, so the following things are for example
* possible:
* 
* -> can be placed in containers of objects of the shared_ptr type
* -> they can be assigned to one another
* -> they can be passed to a function taking a parameter of
* type std::shared_ptr<Widget>.
* -> ...
* 
* None of these things can be done with std::unique_ptrs that differ in the
* types of their custom deleters, because the type of the custom deleter would
* affect the type of the std::unique_ptr.
*/
std::cout << "Part 2: std::shared_ptr design being more flexible" << std::endl;
auto customDeleter1 = [](Widget *pw) { makeLogentry(pw); delete pw; };
// custom deleters,
auto customDeleter2 = [](Widget *pw) { makeLogentry(pw); delete pw; };
// each with a
// different type
std::shared_ptr<Widget> pw1(new Widget, customDeleter1);
std::shared_ptr<Widget> pw2(new Widget, customDeleter2);
std::vector<std::shared_ptr<Widget>> vpw { pw1, pw2 };
/*
* BAD BAD BAD: constructing more than one std::shared_ptr from a single
* raw pointer results in undefined behavior.
*/
std::cout << "Part 3: std::shared_ptr construction error" << std::endl;
//auto pw = new Widget;
// 
//std::shared_ptr<Widget> spw1(pw, loggingDel); // create control
// // block for *pw
//
//std::shared_ptr<Widget> spw2(pw, loggingDel); // create 2nd
// // control block
// // for *pw!
std::shared_ptr<Widget> spw1(new Widget,
// direct use of new
loggingDel);
std::shared_ptr<Widget> spw2(spw1);
// spw2 uses same
// control block as spw1
std::cout << "Part 4: right before end of main" << std::endl;
} 
