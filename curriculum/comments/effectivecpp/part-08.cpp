// rvalue reference
auto&& var2 = var1;
// not rvalue reference
template<typename T>
void f(std::vector<T>&& param);
// rvalue reference
template<typename T>
void f(T&& param);
// not rvalue reference
/*
* Key idea:
*
* Universal references arise in two contexts.
*/
class Widget {};
Widget&& var1 = Widget();
// rvalue reference
// Context 1: function template parameters.
template<typename T>
void f(T&& param);
// param is a universal reference
// Context 2: auto declarations.
auto&& var2 = var1;
// var2 is a universal reference
/*
* Key idea:
*
* For a reference to be universal, type deduction is necessary, but it's not
* sufficient. The form of the reference declaration must also be correct,
* and that form is quite constrained.
*/
#include <utility>
#include <vector>
class Widget {};
template<typename T>
void f(std::vector<T>&& param);
// param is an rvalue reference
template<typename T>
void f(const T&& param);
// param is an rvalue reference
template<typename MyTemplateType>
// param is a
void someFunc(MyTemplateType&& param);
// universal reference
int main(){
std::vector<int> v;
// f(v); // error! can't bind lvalue to
// rvalue reference
}
// TODO: use Boost::TypeIndex instead
//#include "printtype.h"
#include <utility>
#include <iostream>
class Widget {};
template<typename T>
void f(T&& param)
// param is a universal reference{
// TODO: use Boost::TypeIndex instead
//std::cout << Printtype<decltype(param)>().name() << std::endl;
}
int main(){
Widget w;
f(w);
// lvalue passed to f; param's type is
// Widget& (i.e., an lvalue reference)
f(std::move(w));
// rvalue passed to f; param's type is
// Widget&& (i.e., an rvalue reference)
}
/*
* Key idea:
*
* Using std::move with universal references is a bad idea, because that can
* have the effect of unexpectedly modifying lvalues (e.g., local variables).
*/
#include <iostream>
#include <string>
std::string getWidgetName()
// factory function{
return std::string("SomeWidgetName");
}
class Widget {
public:
template<typename T>
void setName(T&& newName)
// universal reference
{ name = std::move(newName); }
// compiles, but is
// bad, bad, bad!
private:
std::string name;
//std::shared_ptr<SomeDataStructure> p; // REMARK: this is not really necessary for this example.
};
int main(){
Widget w;
auto n = getWidgetName();
// n is local variable
w.setName(n);
// moves n into w!
std::cout << n << std::endl;
// n's value now unknown
}
/*
* Key idea:
*
* Overloading for const lvalues and for rvalues could solve the problem,
* but there are drawbacks:
*
* - it's more sourcecode to write and maintain (two functions instead of
* a simple template).
*
* - it can be less efficient.
*
* - such a design has poor scalability: n parameters necessitates 2^n
* overloads.
*/
#include <iostream>
#include <string>
std::string getWidgetName()
// factory function{
return std::string("SomeWidgetName");
}
class Widget {
public:
void setName(const std::string& newName)
// set from
{ name = newName; }
// const lvalue
void setName(std::string&& newName)
// set from
{ name = std::move(newName); }
// rvalue
private:
std::string name;
//std::shared_ptr<SomeDataStructure> p; // REMARK: this is not really necessary for this example.
};
int main(){
Widget w;
auto n = getWidgetName();
// n is local variable
w.setName(n);
// moves n into w!
std::cout << n << std::endl;
// n's value now unknown
w.setName("Adela Novak");
}
/*
* Key idea:
*
* If you're in a function that returns by value, and you're returning an
* object bound to an rvalue reference or a universal reference, you'll want
* to apply std::move or std::forward when you return the reference.
*/
#include <utility>
class Matrix {
public:
Matrix& operator+=(const Matrix& rhs);
};
Matrix& Matrix::operator+=(const Matrix& rhs){
return *this;
}
Matrix
// by-value return
operator+(Matrix&& lhs, const Matrix& rhs){
lhs += rhs;
return std::move(lhs);
// move lhs into return value
//return lhs; // copy lhs into return value
}
/*
* Key idea:
*
* Here, we want to make sure that text's value doesn't get changed by
* sign.setText, because we want to use that value when we call
* signHistory.add. Ergo the use of std::forward on only the final use of the
* universal reference.
*/
// TODO:
// fix sign and signHistory
#include <chrono>
#include <utility>
template<typename T>
// text is
void setSignText(T&& text)
// univ. reference{
sign.setText(text);
// use text, but
// don't modify it
auto now =
// get current time
std::chrono::system_clock::now();
signHistory.add(now,
std::forward<T>(text));
// conditionally cast
}
// text to rvalue
/*
* Key idea:
*
* If the original object is an rvalue, its value should be moved into the
* return value (thus avoiding the expense of making a copy), but if the
* original value is an lvalue, an actual copy must be created.
*
* If the call to std::forward were omitted, frac would be unconditionally
* copied into reduceAndCopy's return value.
*/
#include <utility>
struct Fraction {
void reduce() {};
};
template<typename T>
Fraction
// by value return
reduceAndCopy(T&& frac)
// universal reference param{
frac.reduce();
return std::forward<T>(frac);
// move rvalue into return
}
// value, copy lvalue
/*
* Key idea:
*
* Given a function returning a local variable by value, it is not a good idea
* to turn the copy into a move in the return statement.
*
* The "copying" version of makeWidget can avoid the need to copy the local
* variable w by constructing it in the memory alloted for the function's
* return value. This is known as Return Value Optimization (RVO).
*
* The moving version of makeWidget does just what its name says it does
* (assuming Widget offers a move constructor): it moves the contents of w
* into makeWidget's return value location.
*
* Developers trying to help their compilers optimize by applying std::move to
* a local variable that's being returned are actually limiting the
* optimization options available to their compilers!
*
* When the RVO is permitted, either copy elision takes place or std::move is
* implicitly applied to local objects being returned.
*/
class Widget {};
Widget makeWidget(){
Widget w;
// local variable
// ... // configure w
return w;
// "copy" w into return value
//return std::move(w); // move w into return value
}
// (don't do this!)
Widget makeWidget(Widget w)
// by value parameter of same{
// type as function's return
// ...
return w;
// treat w as rvalue
}
/*
* Key ideas:
*
* rvalue references bind only to objects that are candidates for moving. If
* you have an rvalue reference parameter, you know that the object it's bound
* to may be moved.
*
* rvalue references should be unconditionally cast to rvalues (via std::move)
* when forwarding them to other functions, because they're always bound to
* rvalues.
*/
#include <memory>
#include <string>
class SomeDataStructure {};
class Widget {
public:
Widget(Widget&& rhs)
// rhs is rvalue reference
: name(std::move(rhs.name)),
p(std::move(rhs.p)){
/* ... */ }
private:
std::string name;
std::shared_ptr<SomeDataStructure> p;
};
/*
* Key ideas:
*
* A universal reference, might be bound to an object that's eligible for
* moving. Universal references should be cast to rvalues only if they were
* initialized with rvalues.
*
* Universal references should be conditionally cast to rvalues (via
* std::forward) when forwarding them, because they're only sometimes bound to
* rvalues.
*/
#include <memory>
#include <string>
class Widget {
public:
template<typename T>
void setName(T&& newName)
// newName is
{ name = std::forward<T>(newName); }
// universal reference
private:
std::string name;
};
/*
* Key idea:
*
* The perfect-forwarding constructor will generally match better than the
* copy constructor, which may produce compilation errors if the passed
* parameter is not of the same type as the member variable initialized. To
* force on using the copy constructor, you might pass a const lvalue.
*/
#include <iostream>
#include <string>
std::string nameFromIdx(int idx)
// return std::string{
// corresponding to idx
std::string s("Test");
return s;
}
class Person {
public:
//Person() = default;
template<typename T>
explicit Person(T&& n)
// perfect forwarding ctor;
: name(std::forward<T>(n)) {
// initializes data member
std::cout << "Person(T&&)" << std::endl;
}
explicit Person(int idx)
// int ctor
: name(nameFromIdx(idx)) {
std::cout << "Person(int idx)" << std::endl;
}
//Person(const Person& rhs); // copy ctor
// (compiler-generated)
//Person(Person&&); // move ctor
// (compiler-generated)
private:
std::string name;
};
//class SpecialPerson: public Person {
//public:
// SpecialPerson(const SpecialPerson& rhs) // copy ctor; calls
// : Person(rhs) // base class
// { /* ... */ } // forwarding ctor!
//
// SpecialPerson(SpecialPerson&& rhs) // move ctor; calls
// : Person(std::move(rhs)) // base class
// { /* ... */ } // forwarding ctor!
//};
int main(){{
Person p("Nancy");
//auto cloneOfP(p); // create new Person from p;
// this won't compile!
}{
const Person cp("Nancy");
// object is now const
auto cloneOfP(cp);
// calls copy constructor!
}
}
/*
* Key idea:
*
* This code is not unreasonable, but not as efficient as it could be.
*
*/
#include <chrono>
#include <iostream>
#include <set>
#include <string>
std::multiset<std::string> names;
// global data structure
void log(const std::chrono::system_clock::time_point& t, const char* s){
std::cout << "Making log entry" << std::endl;
}
void logAndAdd(const std::string& name){
auto now =
// get current time
std::chrono::system_clock::now();
log(now, "logAndAdd");
// make log entry
names.emplace(name);
// add name to global data
}
// structure; see Item 42
// for info on emplace
int main(){
std::string petName("Darla");
logAndAdd(petName);
// pass lvalue std::string
logAndAdd(std::string("Persephone"));
// pass rvalue std::string
logAndAdd("Patty Dog");
// pass string literal
}
/*
* Key idea:
*
* The inefficiencies in the second and third calls can be eliminated by
* rewriting logAndAdd to take a universal reference (see Item 24) and, in
* accord with Item 25, std::forwarding this reference to emplace.
*/
#include <chrono>
#include <iostream>
#include <set>
#include <string>
std::multiset<std::string> names;
// global data structure
void log(const std::chrono::system_clock::time_point& t, const char* s){
std::cout << "Making log entry" << std::endl;
}
template<typename T>
void logAndAdd(T&& name){
auto now = std::chrono::system_clock::now();
log(now, "logAndAdd");
names.emplace(std::forward<T>(name));
}
int main(){
std::string petName("Darla");
// as before
logAndAdd(petName);
// as before, copy
// lvalue into multiset
logAndAdd(std::string("Persephone"));
// move rvalue instead
// of copying it
logAndAdd("Patty Dog");
// create std::string
// in multiset instead of
// copying a temporary
// std::string
}
/*
* Key ideas:
*
* logAndAdd is overloaded here. Resolution of calls to the two overloads
* does not always work as expected. The overload taking a universal
* reference is invoked in the last call, and that is probably not what we
* wanted...
*
* Functions taking universal references are the greediest functions in C++.
* They instantiate to create exact matches for almost any type of argument.
* (The few kinds of arguments where this isn't the case are described in
* Item 30.) This is why combining overloading and universal references is
* almost always a bad idea: the universal reference overload vacuums up far
* more argument types than the developer doing the overloading generally
* expects.
*/
#include <chrono>
#include <iostream>
#include <set>
#include <string>
std::multiset<std::string> names;
// global data structure
void log(const std::chrono::system_clock::time_point& t, const char* s){
std::cout << "Making log entry" << std::endl;
}
std::string nameFromIdx(int idx)
// return name{
// corresponding to idx
std::string s("Test");
return s;
}
template<typename T>
void logAndAdd(T&& name){
auto now = std::chrono::system_clock::now();
log(now, "logAndAdd");
names.emplace(std::forward<T>(name));
}
void logAndAdd(int idx){
auto now = std::chrono::system_clock::now();
log(now, "logAndAdd");
names.emplace(nameFromIdx(idx));
}
int main(){
short nameIdx;
std::string petName("Darla");
// as before
logAndAdd(petName);
// as before, these
logAndAdd(std::string("Persephone"));
// calls all invoke
logAndAdd("Patty Dog");
// the T&& overload
logAndAdd(22);
// calls int overload
nameIdx = 1;
// give nameIdx a value
//logAndAdd(nameIdx); // error!
}
/*
* Key Idea:
*
* An alternative to overloading on universal references is to replace pass by
* reference with pass by value. This adheres to the guidance in Item 41 to
* consider passing objects by value when you know you'll copy them..
*/
#include <string>
#include <utility>
std::string nameFromIdx(int idx) {
return std::string("Bart");
}
class Person {
public:
explicit Person(std::string n)
// replaces T&& ctor; see
: name(std::move(n)) {}
// Item 41 for use of std::move
explicit Person(int idx)
// as before
: name(nameFromIdx(idx)) {}
// ...
private:
std::string name;
};
