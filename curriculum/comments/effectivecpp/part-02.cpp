//#include "compute_function_return_type_cpp14.h"
#include "compute_function_return_type_cpp11.h"
int main(){
std::deque<int> d;
authAndAccess(d, 5) = 10;
// authenticate user, return d[5],
// then assign 10 to it;
// this won't compile!
}
/*
* Key idea:
*
* In C++14, a seemingly trivial change in the way you write a return
* statement can affect the deduced type for a function.
*/
decltype(auto) f1(){
int x = 0;
// ...
return x;
// decltype(x) is int, so f1 returns int
}
decltype(auto) f2(){
int x = 0;
// ...
return (x);
// decltype((x)) is int&, so f2 returns int&
}
/*
* Key idea:
*
* Supporting such use means we need to revise the declaration for c to accept
* both lvalues and rvalues, and that means that c needs to be a universal
* reference.
*/
#include <string>
#include <deque>
#include "uref_cpp11.h"
std::deque<std::string> makeStringDeque()
// factory function{
std::deque<std::string> ds;
return ds;
}
int main(){
// make copy of 5th element of deque returned
// from makeStringDeque
auto s = authAndAccess(makeStringDeque(), 5);
}
/*
* Key idea:
*
* decltype almost always parrots back the type of the name or expression you
* give it without any modification.
*/
#include <cstddef>
#include <iostream>
class Widget {};
const int i = 0;
// decltype(i) is const int
bool f(const Widget& w);
// decltype(w) is const Widget&
// decltype(f) is bool(const Widget&)
struct Point {
int x, y;
// decltype(Point::x) is int
};
// decltype(Point::y) is int
Widget w;
// decltype(w) is Widget
template<typename T>
// simplified version of std::vector
class vector {
public:
// ...
T& operator[](std::size_t index);
// ...
};
int main(){
if (f(w)) {}
// decltype(f(w)) is bool
vector<int> v;
// decltype(v) is vector<int>
// ...
if (v[0] == 0) {}
// decltype(v[0]) is int&
}
/*
* Key idea:
*
* It is possible to produce accurate type information using Boost.TypeIndex.
*
*/
#include <iostream>
#include <typeinfo>
#include <vector>
#include <boost/type_index.hpp>
class Widget {};
template<typename T>
void f(const T& param){
using std::cout;
using boost::typeindex::type_id_with_cvr;
// show T
cout << "T = "
<< type_id_with_cvr<T>().pretty_name()
<< '\n';
// show param's type
cout << "param = "
<< type_id_with_cvr<decltype(param)>().pretty_name()
<< '\n';
}
std::vector<Widget> createVec()
// factory function{
std::vector<Widget> vw;
Widget w;
vw.push_back(w);
return vw;
}
int main(){
const auto vw = createVec();
// init vw w/factory return
if (!vw.empty()) {
f(&vw[0]);
// call f
// ...
}
}
/*
* Key idea:
*
* An effective way to get a compiler to show a type it has deduced is to use
* that type in a way that leads to compilation problems. The error message
* reporting the problem is virtually sure to mention the type that's causing
* it.
*/
template<typename T>
// declaration only for TD;
class TD;
// TD = "Type Displayer"
const int theAnswer = 42;
auto x = theAnswer;
auto y = &theAnswer;
//TD<decltype(x)> xType; // elicit errors containing
//TD<decltype(y)> yType; // x's and y's types
/*
* Key idea:
*
* Code editors in IDEs often show the types of program entities (e.g.
* variables, parameters, functions, etc.) when you do something like hover
* your cursor over the entity.
*/
const int theAnswer = 42;
auto x = theAnswer;
auto y = &theAnswer;
/*
* Key idea:
*
* Calls to std::type_info::name are not guaranteed to return anything
* sensible, but implementations try to be helpful. The level of helpfullnes
* varies.
*/
#include <iostream>
#include <typeinfo>
const int theAnswer = 42;
auto x = theAnswer;
auto y = &theAnswer;
int main(){
std::cout << typeid(x).name() << '\n';
// display types for
std::cout << typeid(y).name() << '\n';
// x and y
}
/*
* Key idea:
*
* The results of std::type_info::name are not reliable.
* Compiler diagnostics are a more dependable source of information about the
* results of type deduction.
*/
#include <iostream>
#include <typeinfo>
#include <vector>
class Widget {};
template<typename T>
// declaration only for TD;
class TD;
// TD = "Type Displayer"
template<typename T>
// template function to
void f(const T& param)
// be called{
using std::cout;
cout << "T = " << typeid(T).name() << '\n';
// show T
cout << "param = " << typeid(param).name() << '\n';
// show
// param's
// type
// TD<T> TType; // elicit errors containing
// TD<decltype(param)> paramType; // T's and param's types
}
std::vector<Widget> createVec()
// factory function{
std::vector<Widget> vw;
Widget w;
vw.push_back(w);
return vw;
}
int main(){
const auto vw = createVec();
// init vw w/factory return
if (!vw.empty()) {
f(&vw[0]);
// call f
// ...
}
}
/*
* Key idea:
*
* * Some advantages of using auto are:
* - avoidance of uninitialized variables
* - less verbose variable declarations
* - the ability to directly hold closures
* - the ability to avoid problems related to "type shortcuts"
*/
#include <memory>
#include <unordered_map>
#include <string>
#include <utility>
#include <vector>
#include "Widget.h"
// auto variables have their type deduced from their initializer, so they must
// be initialized;
int x1;
// potentially uninitialized
//auto x2; // error! initializer required
auto x3 = 0;
// fine, x's value is well-defined
// Declaring a local variable whose value is that of a dereferenced iterator:
template<typename It>
// as before
void dwim(It b, It e){
while (b != e) {
auto currValue = *b;
// ...
}
}
// Because auto uses type deduction, it can represent types known only to
// compilers:
auto derefUPLess =
// comparison func.
[](const std::unique_ptr<Widget>& p1,
// for Widgets
const std::unique_ptr<Widget>& p2)
// pointed to by
{ return *p1 < *p2; };
// std::unique_ptr
// In C++14, parameters to lambda expressions may involve auto:
auto derefLess =
// C++14 comparison
[](const auto& p1,
// function for
const auto& p2)
// values pointed
{ return *p1 < *p2; };
// to by anything
// pointer-like
// Problems related to "type shortcuts":
std::vector<int> v;
//unsigned sz = v.size();
auto sz = v.size();
// sz's type is std::vector<int>::size_type
std::unordered_map<std::string, int> m;
int main(){
for (const std::pair<std::string, int>& p : m)
// Don't do this!{
// do something with p
}
for (const auto& p : m)
// Do this: more efficient and{
// easier to type!
// do something with p
}
}
/*
* Key idea:
*
* * Not using auto leads to certain inconveniences.
*/
#include <functional>
#include <memory>
#include "Widget.h"
// Simple joy 1: whether x gets initialized to zero or not, depends on the
// context.
int x;
// Simple joy 2: the simple joy of declaring a local variable to be initialized
// with the value of an iterator.
template<typename It>
// algorithm to dwim ("do what I mean")
void dwim(It b, It e)
// for all elements in range from{
// b to e
while (b != e) {
typename std::iterator_traits<It>::value_type
currValue = *b;
// ...
}
}
// Simple joy 3: the delight of declaring a local variable whose type is that
// of a closure. But the type of a closure is known only to the compiler, hence
// can't be written out...
// Perhaps you're thinking that we don't really need auto to declare a variable
// that holds a closure, because we use a std::function object:
std::function<bool(const std::unique_ptr<Widget>&,
const std::unique_ptr<Widget>&)>
derefUPLess = [](const std::unique_ptr<Widget>& p1,
const std::unique_ptr<Widget>& p2)
{ return *p1 < *p2; };
/*
* Key idea:
*
* The typed initializer idiom forces auto to deduce the type you want it to
* have.
*
* See also comments and discussions in [1-3].
*
* References:
*
* [1] http:
//www.aristeia.com/BookErrata/emc++-errata.html
* [2] http:
//stackoverflow.com/questions/25607216/why-should-i-prefer-the-explicitly-typed-initializer-idiom-over-explicitly-giv
* [3] https:
//herbsutter.com/2013/08/12/gotw-94-solution-aaa-style-almost-always-auto/
*/
#include <vector>
double calcEpsilon()
// return tolerance value{
return 1.0; 
}
int main(){
/* Example 1 */{
float ep = calcEpsilon();
// implicitly convert
// double -> float
}{
// explicitly typed initializer idiom
auto ep = static_cast<float>(calcEpsilon());
}
/* Example 2 */
std::vector<int> c;
double d = 0.5;{
// this obscures the fact that d is converted to an int
int index = d*c.size();
}{
// explicitly typed initializer idiom
auto index = static_cast<int>(d*c.size());
}
}
/*
* Key idea:
*
* "Invisible" proxy types can cause auto to deduce the "wrong" type for an
* initializing expression.
*/
#include <iostream>
#include <vector>
class Widget {};
void processWidget(Widget& w, bool p){
std::cout << "processWidget(Widget&, bool)" << std::endl;
}
std::vector<bool> features(const Widget& w){
std::cout << "features(const Widget&)" << std::endl;
}
int main(){
Widget w;{
bool highPriority = features(w)[5];
// is w high priority?
processWidget(w, highPriority);
// process w in accord
// with its priority
}{
auto highPriority = features(w)[5];
// is w high priority?
processWidget(w, highPriority);
// undefined behavior!
// highPriority contains
// dangling pointer!
}{
// explicitly typed initializer idiom
auto highPriority = static_cast<bool>(features(w)[5]);
processWidget(w, highPriority);
}
}
/*
* TODO: work out this Matrix example, it currently doesn't compile.
*/
class Matrix;
template<typename T1, typename T2>
class Sum {
// TODO: implement implicit conversion from the proxy class to Matrix
operator Matrix() const{
return Matrix();
}
};
class Matrix {
public:
Sum<Matrix, Matrix> operator+(const Matrix& m1, const Matrix m2);
};
int main(){
Matrix m1, m2, m3, m4;
// typed initializer idiom
auto sum = static_cast<Matrix>(m1 + m2 + m3 + m4);
}
/*
* Key idea:
*
* * Empty braces mean no arguments, not an empty std::initializer_list.
*
* * If you want to call a std::initializer_list constructor with an
* empty std::initializer_list, you do it by making the empty braces
* a constructor argument - by putting the empty braces inside the
* parentheses or braces demarcating what you're passing.
*
* * For more discussion, see also blog post [1].
*
* References:
*
* [1] http:
//scottmeyers.blogspot.be/2016/11/help-me-sort-out-meaning-of-as.html
*/
#include <iostream>
#include <vector>
class Widget {
public:
Widget() {
// default ctor
std::cout << "Widget()" << std::endl;
};
Widget(std::initializer_list<int> il) {
// std::init_list ctor
std::cout << "Widget(std::initializer_list<int>)" << std::endl;
};
// ... // no implicit
// conversion funcs
};
int main(){
Widget w1;
// calls default ctor
Widget w2{};
// also calls default ctor
Widget w3();
// most vexing parse! declares a function!
Widget w4({});
// calls std::init_list ctor
// with empty list
Widget w5{{}};
// ditto
}
/*
* Extra code from the blog post [1]. This is the first version, which contained
* some bugs.
*
* References:
*
* [1] http:
//scottmeyers.blogspot.be/2016/11/help-me-sort-out-meaning-of-as.html
*/
#include <iostream>
#include <initializer_list>
class DefCtor {
public:
DefCtor(){}
//explicit DefCtor(){} // now explicit (gcc rejects this...)
};
class DeletedDefCtor {
public:
DeletedDefCtor() = delete;
};
class NoDefCtor {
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
X<DeletedDefCtor> b2{{}};
// il.size = 1
X<NoDefCtor> a1({});
// il.size = 0
X<NoDefCtor> b1{{}};
// il.size = 0
}
