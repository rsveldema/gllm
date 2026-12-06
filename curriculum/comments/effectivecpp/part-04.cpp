// call these only when
double f2(std::unique_ptr<Widget> up) { std::cout << "f2" << std::endl; }
// the appropriate
bool f3(void* ptr) { std::cout << "f3" << std::endl; }
// mutex is locked
template<typename FuncType,
typename MuxType,
typename PtrType>
decltype(auto) lockAndCall(FuncType func,
// C++14
MuxType& mutex,
PtrType ptr){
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
* Using alias declarations is easier to read than function pointers.
*/
#include <string>
// FP is a synonym for a pointer to a function taking an int and
// a const std::string& and returning nothing
typedef void (*FP)(int, const std::string&);
// typedef
// same meaning as above
using FP = void (*)(int, const std::string&);
// alias
// declaration
/*
* Key Idea:
*
* Alias declarations may be templatized (typedefs cannot).
*/
#include <list>
#include <memory>
class Widget {};
template<typename T>
class MyAlloc : public std::allocator<T> {};
template<typename T>
// MyAllocList<T>
using MyAllocList = std::list<T, MyAlloc<T>>;
// is synonym for
// std::list<T,
// MyAlloc<T>>
MyAllocList<Widget> lw;
// client code
/*
* Key Idea:
*
* With alias declaration, dependent types no longer require
* to be preceded by typename (as does the cumbersome "::type" suffix).
*/
#include <list>
#include <memory>
template<typename T>
class MyAlloc : public std::allocator<T> {};
template<typename T>
using MyAllocList = std::list<T, MyAlloc<T>>;
// as before
template<typename T>
class Widget {
private:
MyAllocList<T> list;
// no "typename",
// ... // no "::type"
};
/*
* Key Idea:
*
* Typedefs cannot be templatized, and therefore need to be wrapped
* in a metafunction or container.
*/
#include <list>
#include <memory>
class Widget {};
template<typename T>
class MyAlloc : public std::allocator<T> {};
template<typename T>
// MyAllocList<T>::type
struct MyAllocList {
// is synonym for
typedef std::list<T, MyAlloc<T>> type;
// std::list<T,
};
// MyAlloc<T>>
MyAllocList<Widget>::type lw;
// client code
/*
* Key Idea:
*
* Typedefs cannot be templatized, and therefore need to be wrapped
* in a metafunction or container. In addition, dependent types
* must be preceded by typename.
*/
#include <list>
#include <memory>
template<typename T>
class MyAlloc : public std::allocator<T> {};
template<typename T>
// MyAllocList<T>::type
struct MyAllocList {
// is synonym for
typedef std::list<T, MyAlloc<T>> type;
// std::list<T,
};
// MyAlloc<T>>
template<typename T>
class Widget {
// Widget<T> contains
private:
// a MyAllocList<T>
typename MyAllocList<T>::type list;
// as a data member
// ...
};
/*
* Key Idea:
*
* MyAllocList<T>::type doesn't necessarily refer to a type. 
* Usage of a nested typedef renders it a dependent type, 
* (depending on what T is), and therefore the compiler requires
* preceding the template instantiation with typename.
*/
// TODO: get this to compile!
#include "linked_list_synonym_with_alias_template01.cpp"
class Wine { };
template<>
// MyAllocList specialization
class MyAllocList<Wine> {
// for when T is Wine
private:
enum class WineType
// see Item 10 for info on
{ White, Red, Blush };
// "enum class"
WineType type;
// in this class, type is
// ... // a data member!
};
/*
* Key Idea:
*
* If a new value is added to an enum that is included
* everywhere, the entire system will have to be recompiled.
*/
enum Status { good = 0,
failed = 1,
incomplete = 100,
corrupt = 200,
// audited = 500,
indeterminate = 0xFFFFFFFF
};
/*
* Key Idea:
*
* Forward declaration of enums removes the dependency
* on the enum definition.
*/
enum class Status;
// forward declaration
void continueProcessing(Status s);
// use of fwd-declared enum
/*
* Key Idea:
*
* Scoped enums can be forward-declared.
*/
//enum Color; // error!
enum class Color;
// fine
/*
* Key Idea:
*
* In C++11, the names of scoped enums do not belong to the scope containing
* the enum.
*/
enum class Color { black, white, red };
// black, white, red
// are scoped to Color
auto white = false;
// fine, no other
// "white" in scope
//Color c1 = white; // error! no enumerator named
// "white" is in this scope
Color c2 = Color::white;
// fine
auto c3 = Color::white;
// also fine (and in accord
// with Item4's advice)
/*
* Key Idea:
*
* Unscoped enums implicitly convert to integral types,
* allowing the below to run. Scoped enums are strongly
* typed.
*/
#include <cstddef>
#include <vector>
enum Color { black, white, red };
// unscoped enum
std::vector<std::size_t>
// func. returning
primeFactors(std::size_t x) {
// prime factors of x
std::vector<std::size_t> temp;
return temp;
}
int main(){
Color c = red;
// ...
if (c < 14.5) {
// compare Color to double (!)
auto factors =
// compute prime factors
primeFactors(c);
// of a color (!)
// ...
}
}
/*
* Key Idea:
*
* Scoped enums are strongly typed, and no implicit
* conversions are done. 
*/
#include <cstddef>
#include <vector>
enum class Color { black, white, red };
// enum is now scoped
std::vector<std::size_t>
// func. returning
primeFactors(std::size_t x) {
// prime factors of x
std::vector<std::size_t> temp;
return temp;
}
int main(){
Color c = Color::red;
// as before, but
// with scope qualifier
// if (c < 14.5) { // error! can't compare
// // Color and double
// auto factors = // error! can't pass Color to
// primeFactors(c); // function expecting std::size_t
// // ...
// }
}
/*
* Key Idea:
*
* For scoped enums, no implicit conversion is done. However
* type casting is still valid.
*/
#include <cstddef>
#include <vector>
enum class Color { black, white, red };
// enum is now scoped
std::vector<std::size_t>
// func. returning
primeFactors(std::size_t x) {
// prime factors of x
std::vector<std::size_t> temp;
return temp;
}
int main(){
Color c = Color::red;
// as before, but
// ... // with scope qualifier
if (static_cast<double>(c) < 14.5) {
// odd code, but
// it's valid
auto factors =
// suspect, but
primeFactors(static_cast<std::size_t>(c));
// it compiles
// ...
}
}
/*
* Key Idea:
*
* Every enum has an underlying type determined
* by the compiler - it may choose char, int, or
* any integral type.
*/
enum Color { black, white, red };
enum Status { good = 0,
failed = 1,
incomplete = 100,
corrupt = 200,
indeterminate = 0xFFFFFFFF
};
/*
* Key Idea:
*
* In C++11, all scoped enums have a default underlying type:
* int. It may also be specified explicity, can be forward
* declared, and the type specification can be placed in the
* definition.
*/
#include <cstdint>
enum class Status1;
// underlying type is int
enum class Status2: std::uint32_t;
// underlying type for
// Status is std::uint32_t
// (from <cstdint>)
enum Color: std::uint8_t;
// fwd decl for unscoped enum;
// underlying type is
// std::uint8_t
enum class Status3: std::uint32_t { good = 0,
failed = 1,
incomplete = 100,
corrupt = 200,
audited = 500,
indeterminate = 0xFFFFFFFF
};
/*
* Key Idea:
*
* In C++98 style enums, the names of these unscoped enumerators belong to the
* scope containing the enum, and that means nothing else in that scope may
* have the same name:
*/
enum Color { black, white, red };
// black, white, red are
// in same scope as Color
//auto white = false; // error! white already
// declared in this scope
/*
* Key Idea:
*
* Unscoped enums are useful in referencing std::tuple fields.
*/
#include <string>
#include <tuple>
using UserInfo =
// type alias; see Item 9
std::tuple<std::string,
// name
std::string,
// email
std::size_t> ;
// reputation
int main(){
UserInfo uInfo;
// object of tuple type
// ...
auto val = std::get<1>(uInfo);
// get value of field 1
}
/*
* Key Idea:
*
* Here an unscoped enum is used to reference a field in a
* std::tuple - an improvement to numbered fields.
*
* Since std::get requires a size_t, here we can take
* advantage of implicit conversion which would have otherwise
* be more effort using scoped enums.
*/
#include <string>
#include <tuple>
using UserInfo =
// type alias; see Item 9
std::tuple<std::string,
// name
std::string,
// email
std::size_t> ;
// reputation
int main(){
enum UserInfoFields { uiName, uiEmail, uiReputation };
UserInfo uInfo;
// as before
// ...
auto val = std::get<uiEmail>(uInfo);
// ah, get value of
// email field
}
/*
* Key Idea:
*
* The scoped enum method for referencing std::tuple
* field with an enum - requires a cast to size_t.
* Unscoped enums have an advantage here with implicit
* conversion.
*/
#include <string>
#include <tuple>
using UserInfo =
// type alias; see Item 9
std::tuple<std::string,
// name
std::string,
// email
std::size_t> ;
// reputation
int main(){
enum class UserInfoFields { uiName, uiEmail, uiReputation };
UserInfo uInfo;
// as before
// ...
auto val = std::get<static_cast<std::size_t>(UserInfoFields::uiEmail)>(uInfo);
}
/*
* Key Idea:
*
* Scoped enums require a cast to size_t type in order
* to reference a field in std::tuple. To create a helper
* function, use constexpr since std::get is a template.
*/
#include <string>
#include <tuple>
using UserInfo =
// type alias; see Item 9
std::tuple<std::string,
// name
std::string,
// email
std::size_t> ;
// reputation
template<typename E>
constexpr typename std::underlying_type<E>::type
toUType(E enumerator) noexcept{
return
static_cast<typename
std::underlying_type<E>::type>(enumerator);
}
int main(){
enum class UserInfoFields { uiName, uiEmail, uiReputation };
UserInfo uInfo;
// as before
// ...
auto val = std::get<toUType(UserInfoFields::uiEmail)>(uInfo);
}
/*
* Key Idea:
*
* Scoped enums require a cast to size_t type in order
* to reference a field in std::tuple. To create a helper
* function, use constexpr since std::get is a template.
*/
#include <string>
#include <tuple>
#include <type_traits>
using UserInfo =
// type alias; see Item 9
std::tuple<std::string,
// name
std::string,
// email
std::size_t> ;
// reputation
// Method 1
template<typename E>
// C++14
constexpr std::underlying_type_t<E>
toUType(E enumerator) noexcept{
return static_cast<std::underlying_type_t<E>>(enumerator);
}
// Method 2: using auto return type
//template<typename E> // C++14
//constexpr auto
// toUType(E enumerator) noexcept
//{
// return static_cast<std::underlying_type_t<E>>(enumerator);
//}
int main(){
enum class UserInfoFields { uiName, uiEmail, uiReputation };
UserInfo uInfo;
// as before
// ...
auto val = std::get<toUType(UserInfoFields::uiEmail)>(uInfo);
}
/*
* Key Idea:
*
* A technique to prevent calls with implicit conversions is
* to create deleted overloads for the types.
*/
bool isLucky(int number) { return true; }
// original function
bool isLucky(char) = delete;
// reject chars
bool isLucky(bool) = delete;
// reject bools
bool isLucky(double) = delete;
// reject doubles and
// floats
int main(){
//if (isLucky('a')) {} // is 'a' a lucky number?
// error! call to deleted function
//if (isLucky(true)) {} // is "true"?
// error!
//if (isLucky(3.5)) {} // should we truncate to 3
// before checking for luckiness?
// error!
//if (isLucky(3.5f)) {} // error!
}
