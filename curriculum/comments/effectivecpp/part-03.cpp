/*
* Extra code from the blog post [1]. This is the second version, with the
* bugs removed.
*
* References:
*
* [1] http:
//scottmeyers.blogspot.be/2016/11/help-me-sort-out-meaning-of-as.html
*/
#include <iostream>
#include <initializer_list>
class DefCtor {
int x;
public:
DefCtor(){}
//explicit DefCtor(){} // gcc rejects this...
};
class DeletedDefCtor {
int x;
public:
DeletedDefCtor() = delete;
};
class NoDefCtor {
int x; 
public:
NoDefCtor(int){}
};
template<typename T>
class X {
public:
X() { std::cout << "Def Ctor\n"; }
X(std::initializer_list<T> il){
std::cout << "il.size() = " << il.size() << '\n';
}
};
int main(){
X<DefCtor> a0({});
// il.size = 0
X<DefCtor> b0{{}};
// il.size = 1
X<DeletedDefCtor> a2({});
// il.size = 0
//X<DeletedDefCtor> b2{{}}; // error! attempt to use deleted constructor
X<NoDefCtor> a1({});
// il.size = 0
X<NoDefCtor> b1{{}};
// il.size = 0
}
/**
* Key ideas:
*
* * Initialization values may be specified in many different ways.
*
* * C++11 introduces 'uniform initialization' to address the confusion of
* multiple initialization syntaxes, as well as the fact that they don't
* cover all initialization scenarios.
*
* * A feature of braced initialization is that it prohibits implicit
* narrowing conversions among built-in types.
*/
#include <atomic>
#include <vector>
class Widget {
public:
Widget() {};
Widget(int x) {};
Widget(int i, bool b) {};
// ctors not declaring
Widget(int i, double d) {};
// std::initializer_list params
// Default initialization values for non-static data members.
private:
int x{0};
// fine, x's default value is 0
int y = 0;
// also fine
//int z(0); // error!
};
int main(){{
int x(0);
// initializer is in parentheses
int y = 0;
// initializer follows "="
int z {0};
// initializer is in braces
}{
int z = {0};
// initializer uses "=" and braces
}{
Widget w1;
// call default constructor
Widget w2 = w1;
// not an assignment; calls copy ctor
w1 = w2;
// an assignment; calls copy operator=
}
// Braced initialization{
std::vector<int> v{1, 3, 5};
// v's initial content is 1, 3, 5
}
// Uncopyable objects (e.g. std::atomics) may be initialized
// using braces or parentheses, but not using "=":{
std::atomic<int> ai1{0};
// fine
std::atomic<int> ai2(0);
// fine
//std::atomic<int> ai3 = 0; // error!
}
// Implicit narrowing conversions:
double x, y, z;
//int sum1{x + y + z}; // error! sum of doubles may
// not be expressible as int
// Initialization using parentheses and "=" doesn't check
// for narrowing conversions, because that would break too
// much legacy code:{
int sum2 = x + y + z;
// okay (value of expression
// truncated to an int)
int sum3(x + y + z);
// ditto
}{
Widget w1(10);
// call Widget ctor with argument 10
//Widget w2(); // most vexing parse! declares a function
// named w2 that returns a Widget!
void f(const Widget& w = Widget());
// w's default value is a
// default-constructed
// Widget
}{
Widget w3{};
// calls Widget ctor with no args
}{
void f(const Widget& w = Widget{});
// as before, w's default
// value is a default-
// constructed Widget
}{
auto v1 = -1;
// -1's type is int, and so is v1's
auto v2(-1);
// -1's type is int, and so is v2's
auto v3{-1};
// -1's type is still int, but
// v3's type is std::initializer_list<int>
auto v4 = {-1};
// -1's type remains int, but
// v4's type is std::initializer_list<int>
}
// In constructor calls, parentheses and braces have the same meaning as
// long as std::initializer_list parameters are not involved:{
Widget w1(10, true);
// calls first ctor
Widget w2{10, true};
// also calls first ctor
Widget w3(10, 5.0);
// calls second ctor
Widget w4{10, 5.0};
// also calls second ctor
}
}
/*
* Key idea:
*
* * In constructor calls, parentheses and braces have the same meaning as
* long as std::initializer_list parameters are not involved.
*/
#include <iostream>
class Widget {
public:
Widget(int i, bool b) { std::cout << "Widget(int, bool)" << std::endl; };
// ctors not declaring
Widget(int i, double d) { std::cout << "Widget(int, double)" << std::endl; };
// std::initializer_list params
};
int main(){
// In constructor calls, parentheses and braces have the same meaning as
// long as std::initializer_list parameters are not involved:
Widget w1(10, true);
// calls first ctor
Widget w2{10, true};
// also calls first ctor
Widget w3(10, 5.0);
// calls second ctor
Widget w4{10, 5.0};
// also calls second ctor
}
/*
* Key idea:
*
* * In constructor calls, parentheses and braces have the same meaning as
* long as std::initializer_list parameters are not involved.
*
* * If one or more constructors declare a parameter of type std::initializer_list,
* calls using the braced initialization syntax strongly prefer the overloads
* taking std::initializer_lists. Strongly. If there's any way for compilers
* to construe a call using braced initializer to be to a constructor taking a
* std::initializer_list, compilers will employ that interpretation.
*
* * Even what would normally be copy and move construction can be hijacked by
* std::initializer_list constructors.
*/
#include <iostream>
class Widget {
public:
Widget(int i, bool b) {
// as before
std::cout << "Widget(int, bool)" << std::endl;
};
Widget(int i, double d) {
// as before
std::cout << "Widget(int, double)" << std::endl;
};
Widget(std::initializer_list<long double> il) {
// added
std::cout << "Widget(std::initializer_list<long double>)" << std::endl;
};
operator float() const {
// convert to float
std::cout << "operator float() const" << std::endl;
}
};
int main(){{
Widget w1(10, true);
// uses parens and, as before,
// calls first ctor
Widget w2{10, true};
// uses braces, but now calls
// std::init_list ctor
// (10 and true convert to long double)
Widget w3(10, 5.0);
// uses parens and, as before,
// calls second ctor
Widget w4{10, 5.0};
// uses braces, but now calls
// std::initializer_list ctor
// (10 and 5.0 convert to long double)
Widget w5(w4);
// uses parens, calls copy ctor
Widget w6{w4};
// uses braces, calls
// std::initializer_list ctor
// (w4 converts to float, and float
// converts to long double)
Widget w7(std::move(w4));
// uses parens, calls move ctor
Widget w8{std::move(w4)};
// uses braces, calls
// std::initializer_list ctor
// (for same reason as w6)
}
}
/*
* Key idea:
*
* * Compiler's determiniation to match braced initializers with constructors
* taking std::initializer_lists is so strong, it prevails even if the
* best-match std::initializer_list constructor can't be called.
*/
#include <iostream>
class Widget {
public:
Widget(int i, bool b) {
// as before
std::cout << "Widget(int, bool)" << std::endl;
};
Widget(int i, double d) {
// as before
std::cout << "Widget(int double)" << std::endl;
};
Widget(std::initializer_list<bool> il) {
// element type is
// now bool
std::cout << "Widget(std::initializer_list<bool>)" << std::endl;
};
// ... // no implicit
// conversion funcs
};
int main(){
//Widget w{10, 5.0}; // error! requires narrowing conversions
}
/*
* Key idea:
*
* * Only if there's no way to convert the types of the arguments in a braced
* initializer to the type in a std::initializer_list do compilers fall back
* on normal overload resolution.
*/
#include <iostream>
class Widget {
public:
Widget(int i, bool b) {
// as before
std::cout << "Widget(int, bool)" << std::endl;
};
Widget(int i, double d) {
// as before
std::cout << "Widget(int double)" << std::endl;
};
// std::init_list element type is now std::string
Widget(std::initializer_list<std::string> il) {
// added
std::cout << "Widget(std::initializer_list<std::string>)" << std::endl;
};
// ... // no implicit 
// conversion funcs
};
int main(){{
Widget w1(10, true);
// uses parens, still calls first ctor
Widget w2{10, true};
// uses braces, now calls first ctor
Widget w3(10, 5.0);
// uses parens, still calls second ctor
Widget w4{10, 5.0};
// uses braces, now calls second ctor
}
}
/*
* Key idea:
*
* * If you're a template author, the tension between parentheses and braces
* for object creation can be especially frustrating, because, in general,
* it's not possible to know which should be used.
*/
#include <vector>
template<typename T,
// type of object to create
typename... Ts>
// types of arguments to use
void doSomeWork(Ts&&... params){
// create local T object from params...
// Method 1
T localObject(std::forward<Ts>(params)...);
// using parens
// Method 2
//T localObject{std::forward<Ts>(params)...}; // using braces
}
int main(){
std::vector<int> v;
doSomeWork<std::vector<int>>(10, 20);
}
/*
* Key idea:
*
* * If you create a std::vector of a numeric type (e.g., a std::vector<int>)
* and you pass two arguments to the constructor, whether you enclose those
* arguments in parentheses or braces makes a tremendous difference.
*/
#include <vector>
int main(){
std::vector<int> v1(10, 20);
// use non-std::initializer_list
// ctor: create 10-element
// std::vector, all elements have
// value of 20
std::vector<int> v2{10, 20};
// use std::initializer_list ctor:
// create 2-element std::vector,
// element values are 10 and 20
}
/*
* Key Idea:
*
* Using nullptr improves code clarity especially when auto variables are
* involved.
*/
int* findRecord() {
return nullptr;
}
int main(){{
auto result = findRecord(
/* arguments */ );
if (result == 0) {
}
}{
auto result = findRecord(
/* arguments */ );
if (result == nullptr) {
}
}
}
/*
* Key Idea:
*
* In C++98, passing 0 or NULL to pointer and integral overloads never calls
* the pointer overload. nullptr always calls the pointer overload.
*/
#include <iostream>
// Three overloads of f
void f(int) { std::cout << "f(int)" << std::endl; }
void f(bool) { std::cout << "f(bool)" << std::endl; }
void f(void*) { std::cout << "f(void*)" << std::endl; }
int main(){
f(0);
// calls f(int) overload, not f(void*)
//f(NULL); // might not compile, but typically calls
// f(int) overload. Never calls f(void*)
f(nullptr);
// calls f(void*) overload
}
/*
* Key Ideas:
*
* - nullptr shines especially brightly when templates enter the picture.
*
* - The following code for f1, f2, and f3 can be templatized.
*/
#include <iostream>
#include <memory>
#include <mutex>
class Widget {};
int f1(std::shared_ptr<Widget> spw) { std::cout << "f1" << std::endl; }
// call these only when
double f2(std::unique_ptr<Widget> upw) { std::cout << "f2" << std::endl; }
// the appropriate
bool f3(Widget* pw) { std::cout << "f3" << std::endl; }
// mutex is locked
int main(){
std::mutex f1m, f2m, f3m;
// mutexes for f1, f2, and f3
using MuxGuard =
// C++11 typedef; see Item 9
std::lock_guard<std::mutex>;{
MuxGuard g(f1m);
// lock mutex for f1
auto result = f1(0);
// pass 0 as null ptr to f1
}
// unlock mutex
// ...{
MuxGuard g(f2m);
// lock mutex for f2
auto result = f2(NULL);
// pass NULL as null ptr to f2
}
// unlock mutex
// ...{
MuxGuard g(f3m);
// lock mutex for f3
auto result = f3(nullptr);
// pass nullptr as null ptr to f3
}
// unlock mutex
}
/*
* Key Idea:
*
* lockAndCall is a templatized replacement for f1, f2, and f3.
* It demonstrates how template type deduction requires the null pointer
* argument to be nullptr, while 0 and NULL are deduced to integral type.
*/
#include <iostream>
#include <memory>
#include <mutex>
using MuxGuard =
// C++11 typedef; see Item 9
std::lock_guard<std::mutex>;
class Widget {};
int f1(std::shared_ptr<Widget> sp) { std::cout << "f1" << std::endl; }
// call these only when
double f2(std::unique_ptr<Widget> up) { std::cout << "f2" << std::endl; }
// the appropriate
bool f3(void* ptr) { std::cout << "f3" << std::endl; }
// mutex is locked
template<typename FuncType,
typename MuxType,
typename PtrType>
auto lockAndCall(FuncType func,
MuxType& mutex,
PtrType ptr) -> decltype(func(ptr)){
MuxGuard g(mutex);
return func(ptr);
}
int main(){
std::mutex f1m, f2m, f3m;
// mutexes for f1, f2, and f3
//auto result1 = lockAndCall(f1, f1m, 0); // error!
//auto result2 = lockAndCall(f2, f2m, NULL); // error!
auto result3 = lockAndCall(f3, f3m, nullptr);
// fine
}
/*
* Key Idea:
*
* In C++14, the trailing return type is replaced
* with decltype(auto) as its return type.
*/
#include <iostream>
#include <memory>
#include <mutex>
using MuxGuard =
// C++11 typedef; see Item 9
std::lock_guard<std::mutex>;
class Widget {};
int f1(std::shared_ptr<Widget> sp) { std::cout << "f1" << std::endl; }
