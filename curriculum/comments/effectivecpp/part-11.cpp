// as above
auto betweenB =
std::bind(std::logical_and<>(),
// C++14
std::bind(std::less_equal<>(), lowVal, _1),
std::bind(std::less_equal<>(), _1, highVal));
#include "compress.h"
auto compressRateL =
// w is captured by
[w](CompLevel lev)
// value; lev is
{ return compress(w, lev); }
// passed by value
int main(){
compressRateL(CompLevel::High);
// arg is passed
// by value
}
#include "compress.h"
Widget w;
using namespace std::placeholders;
auto compressRateB = std::bind(compress, w, _1);
int main(){
compressRateB(CompLevel::High);
// how is arg
// passed?
}
class PolyWidget {
public:
template<typename T>
void operator()(const T& param);
}
PolyWidget pw;
auto boundPW = [pw](const auto& param)
// C++14
{ pw(param); };
int main(){
boundPW(1930);
// pass int to
// PolyWidget::operator()
boundPW(nullptr);
// pass nullptr to
// PolyWidget::operator()
boundPW("Rosebud");
// pass string literal to
// PolyWidget::operator()
}
class PolyWidget {
public:
template<typename T>
void operator()(const T& param);
}
PolyWidget pw;
auto boundPW = std::bind(pw, _1);
int main(){
boundPW(1930);
// pass int to
// PolyWidget::operator()
boundPW(nullptr);
// pass nullptr to
// PolyWidget::operator()
boundPW("Rosebud");
// pass string literal to
// PolyWidget::operator()
}
/**
* Key idea:
*
* - Software threads are a limited resource. If you try to create more than the system
* can provide, a std::system_error exception is thrown. This is true even if the function
* you want to run can't throw.
*/
#include <iostream>
#include <thread>
#include <vector>
int doAsyncWork() noexcept
// see Item 14 for noexcept{
std::cout << "doAsyncWork()" << std::endl;
return 1;
}
int main(){
std::vector<std::thread> threads;
unsigned int nr_threads = 10;
// increase this until you get a std::system_error exception...???
for (unsigned int i = 0; i < nr_threads; ++i){
// TODO: why doesn't this work???
//std::thread t(doAsyncWork); // throws if no more
// // threads are available
//threads.push_back(t);
threads.push_back(std::thread(doAsyncWork));
}
for (auto& t : threads){
t.join();
}
return 0;
}
/**
* Key ideas:
*
* - The task-based approach is typically superior to its thread-based counterpart.
*
* - With the task-based approach, it is easy to get access to the return value of doAsyncWork,
* because the future returned from std::async offers the get function.
*
* - The get function also provides access to the exception if doAsyncWork throws an exception.
*/
#include <future>
#include <iostream>
int doAsyncWork(){
std::cout << "doAsyncWork()" << std::endl;
//throw;
return 1;
}
int main(){
auto fut = std::async(doAsyncWork);
// onus of thread mgmt is
// on implementer of
// the Standard Library
int ret = fut.get();
std::cout << "doAsyncWork() returned " << ret << std::endl;
return 0;
}
/**
* Key ideas:
*
* - The task-based approach is typically superior to its thread-based counterpart.
*
* - With the thread-based invocation, there's no straightforward way to get access
* to the return value of doAsyncWork.
*
* - With the thread-based approach, if doAsyncWork throws, the program dies (via a call
* to std::terminate).
*/
#include <iostream>
#include <thread>
int doAsyncWork(){
std::cout << "doAsyncWork()" << std::endl;
//throw;
return 1;
}
int main(){
std::thread t(doAsyncWork);
t.join();
return 0;
}
/**
* Key idea:
*
* std::async's default launch policy is std::launch::async or-ed together with
* std::launch::deferred.
*/
#include <future>
#include <iostream>
void f(){
std::cout << "f()" << std::endl;
}
int main(){
auto fut1 = std::async(f);
// run f using
// default launch
// policy
auto fut2 = std::async(std::launch::async |
// run f either
std::launch::deferred,
// async or
f);
// deferred
fut1.get();
fut2.get();
return 0;
}
/**
* Key idea:
*
* The way to guarantee that std::async will schedule the task for truly
* asynchronous execution is to pass std::launch::async as the first argument
* when you make the call to std::async.
*/
#include <future>
#include <iostream>
void f(){
std::cout << "f()" << std::endl;
}
int main(){
auto fut = std::async(std::launch::async, f);
// launch f
// asynchronously
fut.get();
return 0;
}
/**
* Key idea:
*
* Using std::async with the default launch policy has some interesting implications.
*
* TODO: improve this example.
*/
#include <future>
#include <iostream>
void f(){
std::cout << "f()" << std::endl;
}
int main(){
auto fut = std::async(f);
// run f using default launch policy
}
/**
* Key idea:
*
* This is a C++11 version of a function that acts like std::async, but that
* automatically uses std::launch::async as the launch policy.
*/
#include <future>
#include <iostream>
template<typename F, typename... Ts>
inline
std::future<typename std::result_of<F(Ts...)>::type>
reallyAsync(F&& f, Ts&&... params)
// return future{
// for asynchronous
return std::async(std::launch::async,
// call to f(params...)
std::forward<F>(f),
std::forward<Ts>(params)...);
}
void f(){
std::cout << "f()" << std::endl;
}
int main(){
auto fut = reallyAsync(f);
// run f asynchronously;
// throw if std::async
// would throw
}
/**
* Key idea:
*
* This is a C++14 version of a function that acts like std::async, but that
* automatically uses std::launch::async as the launch policy.
*/
#include <future>
#include <iostream>
template<typename F, typename... Ts>
inline
auto
// C++14
reallyAsync(F&& f, Ts&&... params){
return std::async(std::launch::async,
std::forward<F>(f),
std::forward<Ts>(params)...);
}
void f(){
std::cout << "f()" << std::endl;
}
int main(){
auto fut = reallyAsync(f);
// run f asynchronously;
// throw if std::async
// would throw
}
/**
* Key idea:
*
* The default launch policy's scheduling flexibility often mixes poorly with the use
* of thread_local variables, because it means that if f reads or writes such thread-local
* storage (TLS), it's not possible to predict which thread's variables will be accessed.
*
* TODO: improve this example.
*/
#include <future>
#include <iostream>
void f(){
std::cout << "f()" << std::endl;
}
int main(){
auto fut = std::async(f);
// TLS for f possibly for
// independent thread, but
// possibly for thread
// invoking get or wait on fut
}
/** Key idea:
*
* - The default launch policy's scheduling flexibility also affects
* wait-based for loops using timeouts, because calling wait_for or
* wait_until on a task (see Item 35) that's deferred yields the value
* std::launch::deferred.
*/
#include <future>
using namespace std::literals;
// for C++14 duration
// suffixes; see Item 34
void f()
// f sleeps for 1 second,{
// then returns
std::this_thread::sleep_for(1s);
}
int main(){
auto fut = std::async(f);
// run f asynchronously
// (conceptually)
while (fut.wait_for(100ms) !=
// loop until f has
std::future_status::ready)
// finished running...{
// which may never happen!
// ...
}
}
/** Key idea:
*
* TODO
*
*/
#include <future>
using namespace std::literals;
void f(){
std::this_thread::sleep_for(1s);
}
int main(){
auto fut = std::async(f);
// as above
if (fut.wait_for(0s) ==
// if task is
std::future_status::deferred)
// deferred...{
// ...use wait or get on fut
// to call f synchronously
} else {
// task isn't deferred
while (fut.wait_for(100ms) !=
// infinite loop not
std::future_status::ready) {
// possible (assuming
// f finishes)
// task is neither deferred nor ready,
// so do concurrent work until it's ready
}
// ... // fut is ready
}
}
/*
* If conditionsAreSatisfied() returns true, all is well, but if it returns
* false or throws an exception, the std::thread object t will be joinable when
* its destructor is called at the end of doWork. That would cause program
* execution to be terminated.
*/
#include <functional>
#include <iostream>
#include <thread>
#include <vector>
#include "utils.h"
#if __cplusplus == 201103L
constexpr auto tenMillion = 10000000;
// see Item 15
// for constexpr
#elif __cplusplus == 201402L
constexpr auto tenMillion = 10'000'000;
// C++14
#endif
bool doWork(std::function<bool(int)> filter,
// returns whether
int maxVal = tenMillion)
// computation was{
// performed; see
// Item 2 for
// std::function
std::vector<int> goodVals;
// values that
// satisfy filter
std::thread t([&filter, maxVal, &goodVals]
// populate{
// goodVals
for (auto i = 0; i <= maxVal; ++i)
{ if (filter(i)) goodVals.push_back(i); }
});
auto nh = t.native_handle();
// use t's native
// ... // handle to set
// t's priority
if (conditionsAreSatisfied()) {
t.join();
// let t finish
performComputation(goodVals);
return true;
// computation was
}
// performed
return false;
// computation was
}
// not performed
int main(){
std::function<bool(int)> filter = someFilter;
doWork(filter, 10);
}
#include "ThreadRAII.h"
#include "utils.h"
#include <functional>
#if __cplusplus == 201103L
constexpr auto tenMillion = 10000000;
// see Item 15
// for constexpr
#elif __cplusplus == 201402L
constexpr auto tenMillion = 10'000'000;
// C++14
#endif
bool doWork(std::function<bool(int)> filter,
// as before
int maxVal = tenMillion){
std::vector<int> goodVals;
// as before
ThreadRAII t(
std::thread([&filter, maxVal, &goodVals]{
for (auto i = 0; i <= maxVal; ++i)
{ if (filter(i)) goodVals.push_back(i); }
}),
ThreadRAII::DtorAction::join
// RAII action
);
auto nh = t.get().native_handle();
// ...
if (conditionsAreSatisfied()) {
t.get().join();
performComputation(goodVals);
return true;
}
return false;
}
int main(){
std::function<bool(int)> filter = someFilter;
doWork(filter, 10);
}
#include <future>
#include <vector>
// this container *might* block in its dtor, because one or more
// contained futures could refer to a shared state for a non-
// deferred task launched via std::async
std::vector<std::future<void>> futs;
// see Item 39 for info
// on std::future<void>
class Widget {
// Widget objects *might*
public:
// block in their dtors
// ...
private:
std::shared_future<double> fut;
};
#include <future>
#include <thread>
#include <utility>
int calcValue() { return 1; };
// func to run
int main(){
// begin block
std::packaged_task<int()>
// wrap calcValue so it
pt(calcValue);
// can run asynchronously
auto fut = pt.get_future();
// get future for pt
std::thread t(std::move(pt));
// run pt on t
// ... // see below
}
// end block
