#!/usr/bin/env python3
import faulthandler, signal, sys, runpy, os, logging, threading, traceback

# Enable faulthandler and register SIGUSR1 to dump all threads
faulthandler.enable(all_threads=True)
try:
    faulthandler.register(signal.SIGUSR1, all_threads=True)
except Exception:
    pass

# Basic logging to stdout (so it goes to your redirected agvlog.txt)
logging.basicConfig(level=logging.INFO,
                    format='[%(asctime)s] %(levelname)s %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])

# Uncaught exception hooks (main thread + threads)
def _log_unhandled(exctype, value, tb):
    logging.error("Uncaught exception", exc_info=(exctype, value, tb))
    traceback.print_exception(exctype, value, tb)
sys.excepthook = _log_unhandled

def _thread_excepthook(args):
    logging.error("Uncaught thread exception", exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
threading.excepthook = _thread_excepthook

# --- argument check ---
if len(sys.argv) < 2:
    print("Usage: run_debug.py <args-for-src/main.py...>")
    sys.exit(1)

# Ensure 'src' directory is on sys.path BEFORE running src/main.py
project_root = os.getcwd()
src_path = os.path.join(project_root, 'src')
if os.path.isdir(src_path) and src_path not in sys.path:
    sys.path.insert(0, src_path)

# Emulate running the script file: set argv[0] like 'src/main.py'
sys.argv = [os.path.join('src', 'main.py')] + sys.argv[1:]

# Run the script
runpy.run_path(os.path.join('src', 'main.py'), run_name='__main__')
