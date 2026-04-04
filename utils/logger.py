import sys
from datetime import datetime

class Logger:
    # Colors for terminal
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

    @staticmethod
    def _get_time():
        return datetime.now().strftime("%H:%M:%S")

    @staticmethod
    def info(msg):
        print(f"[{Logger._get_time()}] {Logger.BLUE}INFO{Logger.ENDC}  | {msg}")

    @staticmethod
    def success(msg):
        print(f"[{Logger._get_time()}] {Logger.GREEN}PASS{Logger.ENDC}  | {Logger.BOLD}{msg}{Logger.ENDC}")

    @staticmethod
    def warn(msg):
        print(f"[{Logger._get_time()}] {Logger.YELLOW}WARN{Logger.ENDC}  | {msg}")

    @staticmethod
    def error(msg):
        print(f"[{Logger._get_time()}] {Logger.RED}FAIL{Logger.ENDC}  | {msg}")

    @staticmethod
    def analysis_start(filename):
        print(f"\n{Logger.BOLD}🚀 Starting AI Analysis: {Logger.BLUE}{filename}{Logger.ENDC}")

    @staticmethod
    def detail(key, val):
        print(f"      ┕ {key}: {Logger.YELLOW}{val}{Logger.ENDC}")

logger = Logger()
