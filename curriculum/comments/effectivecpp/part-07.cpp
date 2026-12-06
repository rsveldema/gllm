/*
* Key idea:
*
* Use std::weak_ptr for std::shared_ptr-like pointers that can dangle.
*/
#include <memory>
#include <unordered_map>
class Widget {};
//class WidgetID {};
typedef int WidgetID;
std::unique_ptr<const Widget> loadWidget(WidgetID id){
return nullptr;
}
std::shared_ptr<const Widget> fastLoadWidget(WidgetID id){
static std::unordered_map<WidgetID,
std::weak_ptr<const Widget>> cache;
auto objPtr = cache[id].lock();
// objPtr is std::shared_ptr
// to cached object (or null
// if object's not in cache)
if (!objPtr) {
// if not in cache,
objPtr = loadWidget(id);
// load it
cache[id] = objPtr;
// cache it
}
return objPtr;
}
int main(){
auto spw =
// after spw is constructed,
std::make_shared<Widget>();
// the pointed-to Widget's
// ref count (RC) is 1. (See
// Item 21 for info on
// std::make_shared.)
// ...
std::weak_ptr<Widget> wpw(spw);
// wpw points to same Widget
// as spw. RC remains 1
// ...
spw = nullptr;
// RC goes to 0, and the
// Widget is destroyed.
// wpw now dangles
if (wpw.expired()) {
// if wpw doesn't point
}
// to an object...
std::shared_ptr<Widget> spw1 = wpw.lock();
// if wpw's expired,
// spw1 is null
auto spw2 = wpw.lock();
// same as above,
// but uses auto
std::shared_ptr<Widget> spw3(wpw);
// if wpw's expired,
// throw std::bad_weak_ptr
}
/*
* Key ideas:
*
* - Using std::make_unique and std::make_shared is preferable because you
* don't have to repeat the type begin created.
*
* - Using std::make_unique and std::make_shared is more exception safe.
*
* - A special feature of std::make_shared is improved efficiency.
*/
// TODO: this doesn't compile yet, make it to compile!
#include <iostream>
#include <memory>
#include <vector>
class Widget {};
class ReallyBigType {
/* ... */ };
void processWidget(std::shared_ptr<Widget> spw, int priority){
std::cout << "Processing Widget... done." << std::endl;
}
int computePriority(){
std::cout << "Computing priority... done." << std::endl;
return 1;
}
void cusDel(Widget *ptr)
// custom{
// deleter
std::cout << "Custom deleter." << std::endl;
}
int main(){
// Limitation 1: none of the make functions permit the specification of custom deleters.
auto widgetDeleter = [](Widget* pw) {
/* ... */ };
std::unique_ptr<Widget, decltype(widgetDeleter)>
upw(new Widget(), widgetDeleter);
std::shared_ptr<Widget> spw(new Widget(), widgetDeleter);
// Limitation 2: within the make function, the perfect forwarding code uses
// parentheses, not braces. The bad news of this is that if you want to
// construct your pointed-to object using a braced initializer, you must use
// new directly.{
auto upv = std::make_unique<std::vector<int>>(10,20);
auto spv = std::make_shared<std::vector<int>>(10,20);
}{
// create std::initializer_list
auto initList = {10, 20};
// create std::vector using std::initializer_list ctor
auto spv = std::make_shared<std::vector<int>>(initList);
}
// Limitation 3 (only for make_shared){
auto pBigObj =
// create very large
std::make_shared<ReallyBigType>();
// object via
// std::make_shared
// create std::shared_ptrs and std::weak_ptrs to
// large object, use them to work with it
// final std::shared_ptr to object destroyed here,
// but std::weak_ptrs to it remain
// during this period, memory formerly occupied
// by large object remains allocated
// final std::weak_ptr to object destroyed here;
// memory for control block and object is released
}{
std::shared_ptr<ReallyBigType> pBigObj(new ReallyBigType);
// create very large
// object via new
// as before, create std::shared_ptrs and
// std::weak_ptrs to object, use them with it
// final std::shared_ptr to object destroyed here,
// but std::weak_ptrs to it remain
// memory for object is deallocated
// during this period, only memory for
// the control block remains allocated
// final std::weak_ptr to object destroyed here;
// memory for control block and object is released
}
// Exception-unsafe call
processWidget(
// as before
std::shared_ptr<Widget>(new Widget, cusDel),
// potential
computePriority()
// resource
);
// leak!
// Exception-safe calls{
std::shared_ptr<Widget> spw(new Widget, cusDel);
processWidget(spw, computePriority());
// correct, but not
// optimal; see below
processWidget(std::move(spw),
// both efficient and
computePriority());
// exception safe
}
}
/*
* Key ideas:
*
* - Using std::make_unique and std::make_shared is preferable because you
* don't have to repeat the type begin created.
*
* - Using std::make_unique and std::make_shared is more exception safe.
*
* - A special feature of std::make_shared is improved efficiency.
*/
#include <iostream>
#include <memory>
#include <vector>
class Widget {};
void processWidget(std::shared_ptr<Widget> spw, int priority){
std::cout << "Processing Widget... done." << std::endl;
}
int computePriority(){
std::cout << "Computing priority... done." << std::endl;
}
int main(){
// Reason 1: no need to type the type twice.
auto upw1(std::make_unique<Widget>());
// with make func
std::unique_ptr<Widget> upw2(new Widget());
// without make func
auto spw1(std::make_shared<Widget>());
// with make func
std::shared_ptr<Widget> spw2(new Widget());
// without make func
// Reason 2: using the make_* versions is more exception safe.
processWidget(std::shared_ptr<Widget>(new Widget),
// potential
computePriority());
// resource
// leak!
processWidget(std::make_shared<Widget>(),
// no potential
computePriority());
// resource leak
// Reason 3: a special feature of make_shared is improved efficiency.{
std::shared_ptr<Widget> spw(new Widget);
}{
auto spw = std::make_shared<Widget>();
}
}
/*
* Key idea:
*
* std::make_unique is not part of C++11, but a basic version of it is easy
* to write yourself.
*/
template<typename T, typename... Args>
std::unique_ptr<T> make_unique(Args&&... args){
return std::unique_ptr<T>(new T(std::forward<Args>(args)...));
}
/*
* Key Idea:
*
* The Pimpl Idiom implemented C++98-style:
* all the data members are replaced with a pointer
* to struct defined here in the implementation file.
*/
#include "widget.h"
// in impl. file "widget.cpp"
#include "gadget.h"
#include <string>
#include <vector>
struct Widget::Impl {
// definition of Widget::Impl
std::string name;
// with data members formerly
std::vector<double> data;
// in Widget
Gadget g1, g2, g3;
};
Widget::Widget()
// allocate data members for
: pImpl(new Impl)
// this Widget object
{}
Widget::~Widget()
// destroy data members for
{ delete pImpl; }
// this object
#include "widget.h"
int main(){
Widget w1;
auto w2(std::move(w1));
// move-construct w2
w1 = std::move(w2);
// move-assign w1
}
/*
* Key Idea:
*
* std::shared_ptr doesn't require pointed-to types to be
* complete, and hence no special member functions need to
* be defined here.
*/
#include <memory>
#include <string>
// in "widget.cpp"
#include <vector>
#include "gadget.h"
#include "widget.h"
struct Widget::Impl {
// as before
std::string name;
std::vector<double> data;
Gadget g1, g2, g3;
};
Widget::Widget()
// per Item 22 create
: pImpl(std::make_shared<Impl>())
// std::unique_ptr
{}
// via std::make_unique
#include "widget.h"
int main(){
Widget w;
// error
}
/*
* Key Idea:
*
* Implementation of the Pimpl Idiom in C++11 -
* replaces the raw pointer with a smart pointer.
*
* Note that this compiles, but will fail for clients
* because the destructor is not implemented.
*/
#include "widget.h"
// in "widget.cpp"
#include "gadget.h"
#include <memory>
#include <string>
#include <vector>
struct Widget::Impl {
// as before, definition of
std::string name;
// Widget::Impl
std::vector<double> data;
Gadget g1, g2, g3;
};
Widget::Widget()
// per Item 22 create
: pImpl(std::make_unique<Impl>())
// std::unique_ptr
{}
// via std::make_unique
//Widget::~Widget() // ~Widget definition
//{}
Widget::~Widget() = default;
// same effect as above
Widget::Widget(Widget&& rhs) = default;
// defini-
Widget& Widget::operator=(Widget&& rhs) = default;
// tions
Widget::Widget(const Widget& rhs)
// copy ctor
: pImpl(std::make_unique<Impl>(*rhs.pImpl))
{}
Widget& Widget::operator=(const Widget& rhs)
// copy operator={
*pImpl = *rhs.pImpl;
return *this;
}
/*
* Key ideas:
*
* - text is not moved into value, it is copied.
* - two lessons learned:
* 1) don't declare objects const if you want to be able to move from
* them.
* 2) std::move not only doesn't actually move anything, it doesn't even
* guarantee that the object it's casting will be eligible to be moved.
*
*/
#include <string>
class Annotation {
public:
//explicit Annotation(std::string text); // param to be copied,
// // so per Item 41,
// // pass by value
explicit Annotation(const std::string text)
: value(std::move(text))
// "move" text into value; this code{
/* ... */ } // doesn't do what it seems to!
private:
std::string value;
};
/*
* Key idea:
*
* std::forward requires both a function argument (rhs.s) and a template type
* argument (std::string).
*/
#include <string>
class Widget {
public:
Widget(Widget&& rhs)
// unconventional,
: s(std::forward<std::string>(rhs.s))
// undesirable
{ ++moveCtorCalls; }
// implementation
private:
static std::size_t moveCtorCalls;
std::string s;
};
/*
* Key idea:
*
* - std::move's attractions are convenience, reduced likelihood of error, and
* greater clarity.
*
* - std::move requires only a functino argument (rhs.s)
*/
#include <string>
class Widget {
public:
Widget(Widget&& rhs)
: s(std::move(rhs.s))
{ ++moveCtorCalls; }
private:
static std::size_t moveCtorCalls;
std::string s;
};
/*
* Key idea:
*
* In essence, std::move casts its argument to an rvalue, and that's all it
* does.
*/
#include <type_traits>
using std::remove_reference;
template<typename T>
// in namespace std
typename remove_reference<T>::type&&
move(T&& param){
using ReturnType =
// alias declaration;
typename remove_reference<T>::type&&;
// see Item 9
return static_cast<ReturnType>(param);
}
/*
* Key idea:
*
* std::move can be easily implemented in C++14 thanks to function return type
* deduction and to the Standard Library's alias template
* std::remove_reference_t.
*/
#include <type_traits>
using std::remove_reference_t;
template<typename T>
// C++14 only; still
auto move(T&& param)
// in namespace std{
using ReturnType = remove_reference_t<T>&&;
return static_cast<ReturnType>(param);
}
#include "typical_use_of_std_forward.h"
#include <iostream>
void process(Widget& lvalArg) {
std::cout << "process(Widget&)" << std::endl;
}
void process(Widget&& rvalArg) {
std::cout << "process(Widget&&)" << std::endl;
}
int main(){
Widget w;
logAndProcess(w);
// call with lvalue
logAndProcess(std::move(w));
// call with rvalue
}
/*
* Key idea:
*
* If you see "T&&" without type deduction, you're looking at an rvalue
* reference.
*/
class Widget {};
void f(Widget&& param);
// no type deduction;
// param is an rvalue reference
Widget&& var1 = Widget();
// no type deduction;
// var1 is an rvalue reference
/*
* Key idea:
*
* auto universal references crop up quite a lot in C++14, because C++14
* lambda expressions may declare auto&& parameters.
*/
#include <utility>
auto timeFuncInvocation =
[](auto&& func, auto&&... params)
// C++14{
// start timer;
std::forward<decltype(func)>(func)(
// invoke func
std::forward<decltype(params)>(params)...
// on params
);
// stop timer and record elapsed time;
};
/*
* Key idea:
*
* It seems reasonable to assume that if you see "T&&" in source code, you're
* looking at an rvalue reference. However, it's not quite that simple.
*/
#include <vector>
class Widget {};
void f(Widget&& param);
// rvalue reference
Widget&& var1 = Widget();
