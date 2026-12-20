import sys; sys.path.insert(0, "."); import lib
code = lib.PRE + sys.argv[1]
print(lib.send("execute_code", {"code": code}, port=9878).get("result"))
