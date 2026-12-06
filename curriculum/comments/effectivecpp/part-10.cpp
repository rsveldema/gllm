/*
* Key ideas: TODO
*
* TODO: fix compile error
*/
#include "Widget.h"
#include "utils.h"
#include <algorithm>
#include <functional>
#include <memory>
#include <vector>
int computeSomeValue1(){
return 1;
}
int computeSomeValue2(){
return 2;
}
int computeDivisor(int calc1, int calc2){
return calc1 + calc2;
}
void addDivisorFilter(){
auto calc1 = computeSomeValue1();
auto calc2 = computeSomeValue2();
auto divisor = computeDivisor(calc1, calc2);
filters.emplace_back(
// danger!
[&](int value) { return value % divisor == 0; }
// ref to
// divisor
);
// will
// dangle!
filters.emplace_back(
[&divisor](int value)
// danger! ref to
{ return value % divisor == 0; }
// divisor will
);
// still dangle
filters.emplace_back(
// now
[=](int value) { return value % divisor == 0; }
// divisor
);
// can't
// dangle
}
void addDivisorFilter2(){
static auto calc1 = computeSomeValue1();
// now static
static auto calc2 = computeSomeValue2();
// now static
static auto divisor =
// now static
computeDivisor(calc1, calc2);
filters.emplace_back(
[=](int value)
// captures nothing!
{ return value % divisor == 0; }
// refers to above static
);
++divisor;
// modify divisor
}
template<typename C>
void workWithContainer(const C& container){
auto calc1 = computeSomeValue1();
// as above
auto calc2 = computeSomeValue2();
// as above
auto divisor = computeDivisor(calc1, calc2);
// as above
using ContElemT = typename C::value_type;
// type of
// elements in
// container
using std::begin;
// for
using std::end;
// genericity;
// see Item 13
// C++11 version
if (std::all_of(
// if all values
begin(container), end(container),
// in container
[&](const ContElemT& value)
// are multiple
{ return value % divisor == 0; })
// of divisor...
) {
// ... // they are...
} else {
// ... // at least one
}
// isn't...
// C++14 version:
if (std::all_of(begin(container), end(container),
[&](const auto& value)
// C++14
{ return value % divisor == 0; }))
{ } else { }
}
void doSomeWork(){
auto pw =
// create Widget; see
std::make_unique<Widget>();
// Item 21 for
// std::make_unique
pw->addFilter();
// add filter that uses
// Widget::divisor
}
// destroy Widget; filters
// now holds dangling pointer!
int main(){
filters.emplace_back(
// see Item 42 for
[](int value) { return value % 5 == 0; }
// info on
);
// emplace_back
}
#include "utils.h"
FilterContainer filters;
// filtering funcs
#include "Widget.h"
bool Widget::isValidated() const { return true; }
bool Widget::isProcessed() const { return true; }
bool Widget::isArchived() const { return true; }
/**
* Key idea:
*
* Example showing how you can accomplish move capture in a language lacking
* support for move capture.
*
* A lambda expression is simply a way to cause a class to be generated and an
* object of that type to be created. There is nothing you can do with a
* lambda that you can't do by hand.
*/
#include <memory>
#include "Widget.h"
class IsValAndArch {
// "is validated
public:
// and archived"
using DataType = std::unique_ptr<Widget>;
explicit IsValAndArch(DataType&& ptr)
// Item 25 explains
: pw(std::move(ptr)) {}
// use of std::move
bool operator()() const
{ return pw->isValidated() && pw->isArchived(); }
private:
DataType pw;
};
int main(){
// REMARK: due to the use of std::make_unique, this line is C++14 and not
// C++11!!!
auto func = IsValAndArch(std::make_unique<Widget>());
}
/**
* Key idea:
*
* C++14 example showing how one can use init capture to move a
* std::unique_ptr into a closure.
*/
#include <memory>
#include <utility>
#include "Widget.h"
int main(){
auto pw = std::make_unique<Widget>();
// create Widget; see
// Item 21 for info on
// std::make_unique
// configure *pw{
auto func = [pw = std::move(pw)]
// init data mbr
{ return pw->isValidated()
// in closure w/
&& pw->isArchived(); };
// std::move(pw)
}{
auto func = [pw = std::make_unique<Widget>()]
// init data mem
{ return pw->isValidated()
// in closure w/
&& pw->isArchived(); };
// result of call
// to make_unique
}
}
/**
* Key idea:
*
* C++11 example showing how you can emulate move capture in C++11 by
*
* 1. moving the object to be captured into a function object produced by
* std::bind and
* 2. giving the lambda a reference to the "captured" object.
*/
#include <functional>
#include <utility>
#include <vector>
int main(){
std::vector<double> data;
// object to be moved
// into closure
// ... // populate data{
auto func =
std::bind(
// C++11 emulation
[](const std::vector<double>& data)
// of init capture{
/* uses of data */ },
std::move(data)
);
}{
auto func =
std::bind(
// C++11 emulation
[](std::vector<double>& data) mutable
// of init capture{
/* uses of data */ }, // for mutable lambda
std::move(data)
);
}
}
/**
* Key idea:
*
* C++14 example showing how you can create a local std::vector, put an
* appropriate set of values into it, and then move it into a closure.
*/
#include <utility>
#include <vector>
int main(){
std::vector<double> data;
// object to be moved
// into closure
// ... // populate data
auto func = [data = std::move(data)]
// C++14 init capture{
/* uses of data */ };
}
/**
* Key idea:
*
* Example demonstrating how to use std::bind to emulate move capture.
*/
#include <functional>
#include <memory>
#include <utility>
#include "Widget.h"
int main(){{
// C++14 version
auto func = [pw = std::make_unique<Widget>()]
// as before,
{ return pw->isValidated()
// create pw
&& pw->isArchived(); };
// in closure
}{
// C++11 emulation
auto func = std::bind(
[](const std::unique_ptr<Widget>& pw)
{ return pw->isValidated()
&& pw->isArchived(); },
std::make_unique<Widget>()
// REMARK: this is C++14!!!
);
}
}
/**
* Key idea:
*
* Use decltype on auto&& parameters to std::forward them.
*/
#include <utility>
int normalize(int x) { return x; }
int func(int x) { return x; }
int main(){{
// If normalize treats lvalues differently from rvalues, this lambda isn't
// really written properly, because it always passes an lvalue (the
// parameter x) to normalize, even if the argument that was passed to the
// lambda was an rvalue.
auto f = [](auto x){ return func(normalize(x)); };
}{
auto f =
[](auto&& param)
{ return func(normalize(std::forward<decltype(param)>(param))); };
}{
// C++14 lambdas can also be variadic.
auto f =
[](auto&&... params)
{ return func(normalize(std::forward<decltype(params)>(params)...)); };
}
}
#include "alarm.h"
#include "alarm_extra.h"
auto setSoundL =
[](Sound s){
using namespace std::chrono;
using namespace std::literals;
// for C++14 suffixes
setAlarm(steady_clock::now() + 1h,
// fine, calls
s,
// 3-arg version
30s);
// of setAlarm
};
int main(){
setSoundL(Sound::Siren);
// body of setAlarm may
// well be inlined here
}
#include "alarm.h"
// setSoundL ("L" for "lambda") is a function object allowing a
// sound to be specified for a 30-sec alarm to go off an hour
// after it's set
auto setSoundL =
[](Sound s){
// make std::chrono components available w/o qualification
using namespace std::chrono;
setAlarm(steady_clock::now() + hours(1),
// alarm to go off
s,
// in an hour for
seconds(30));
// 30 seconds
};
int main(){
setSoundL(Sound::Siren);
// body of setAlarm may
// well be inlined here
}
#include "alarm.h"
auto setSoundL =
[](Sound s){
using namespace std::chrono;
using namespace std::literals;
// for C++14 suffixes
setAlarm(steady_clock::now() + 1h,
// C++14, but // fine, calls
s,
// same meaning // 3-arg version
30s);
// as above // of setAlarm
};
int main(){
setSoundL(Sound::Siren);
// body of setAlarm may
// well be inlined here
}
#include "alarm.h"
#include "alarm_extra.h"
using namespace std::chrono;
// as above
using namespace std::literals;
using namespace std::placeholders;
// needed for use of "_1"
//auto setSoundB = // error! which
// std::bind(setAlarm, // setAlarm?
// std::bind(std::plus<>(),
// steady_clock::now(),
// 1h),
// _1,
// 30s);
using SetAlarm3ParamType = void(*)(Time t, Sound s, Duration d);
auto setSoundB =
// now
std::bind(static_cast<SetAlarm3ParamType>(setAlarm),
// okay
std::bind(std::plus<>(),
steady_clock::now(),
1h),
_1,
30s);
int main(){
setSoundB(Sound::Siren);
// body of setAlarm is less
// likely to be inlined here
}
#include "alarm.h"
using namespace std::chrono;
// as above
using namespace std::placeholders;
auto setSoundB =
std::bind(setAlarm,
std::bind(std::plus<steady_clock::time_point>(), steady_clock::now(), hours(1)),
_1,
seconds(30));
int main(){
setSoundB(Sound::Siren);
// body of setAlarm is less
// likely to be inlined here
}
#include "alarm.h"
using namespace std::chrono;
// as above
using namespace std::literals;
using namespace std::placeholders;
// needed for use of "_1"
auto setSoundB =
// "B" for "bind"
std::bind(setAlarm,
std::bind(std::plus<>(), steady_clock::now(), 1h),
_1,
30s);
int main(){
setSoundB(Sound::Siren);
// body of setAlarm is less
// likely to be inlined here
}
#include "alarm.h"
using namespace std::chrono;
// as above
using namespace std::literals;
using namespace std::placeholders;
// needed for use of "_1"
auto setSoundB =
// "B" for "bind"
std::bind(setAlarm,
steady_clock::now() + 1h,
// incorrect! see below
_1,
30s);
auto betweenL =
// C++11 version
[lowVal, highVal]
(int val)
{ return lowVal <= val && val <= highVal; };
auto betweenL =
[lowVal, highVal]
(const auto& val)
// C++14
{ return lowVal <= val && val <= highVal; };
auto betweenB =
// C++11 version
std::bind(std::logical_and<bool>(),
std::bind(std::less_equal<int>(), lowVal, _1),
std::bind(std::less_equal<int>(), _1, highVal));
using namespace std::placeholders;
