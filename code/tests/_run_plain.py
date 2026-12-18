"""Fallback test runner when pytest is not installed: runs every test_* function of every tests/test_*.py."""
import glob
import importlib.util
import os
import sys
import traceback

here = os.path.dirname(os.path.abspath(__file__))
failed = passed = 0
for path in sorted(glob.glob(os.path.join(here, "test_*.py"))):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:
        failed += 1
        print("IMPORT FAIL", os.path.basename(path))
        traceback.print_exc()
        continue
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        try:
            getattr(mod, name)()
            passed += 1
            print("ok  ", os.path.basename(path), name)
        except Exception:
            failed += 1
            print("FAIL", os.path.basename(path), name)
            traceback.print_exc()
print(f"{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
