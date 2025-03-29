# Python program made for the Synoptic Project
# Provides a simple custom logger class with ANSI colour-coded terminal output.
# Created by Jakub Swiniarski
# ID: 22544938

import sys

# Define constants for log levels for clarity and maintainability
LEVEL_PRODUCTION = 0
LEVEL_TESTING = 1
LEVEL_INVALID = -1

# Define ANSI escape codes for colours
COLOR_RESET = "\033[0m"  # Resets the colour back to normal
COLOR_RED = "\033[91m"  # Error
COLOR_YELLOW = "\033[93m"  # Warning
COLOR_BLUE = "\033[94m"  # Info
COLOR_GREEN = "\033[92m"  # Success


# Custom logger with ANSI colour coding for terminal outputs.
# Provides methods for different log levels:
#   .error: For critical faults (always shown).
#   .warning: For non-critical issues (always shown).
#   .info: For informational messages (shown only in TESTING level).
#   .success: For successful operations (always shown).
class Logger:
    # Store the determined log level internally
    _log_level: int

    def __init__(self, debug_level: str):
        # Use a match case statement,
        # to validate the correct initialisation of the logger class.
        match debug_level.strip().upper():
            case "TESTING":
                self._log_level = LEVEL_TESTING
            case "PRODUCTION":
                self._log_level = LEVEL_PRODUCTION
            case _:
                self._log_level = LEVEL_INVALID

        if self._log_level == LEVEL_INVALID:
            # Use print to stderr and raise an exception for invalid initialisation
            error_message = (
                f"{COLOR_RED}Logger NOT STARTED. Invalid debug_level: "
                f"'{debug_level}'. Must be 'TESTING' or 'PRODUCTION'.{COLOR_RESET}"
            )
            print(error_message, file=sys.stderr)
            raise ValueError(f"Invalid debug_level: '{debug_level}'")
        else:
            # Use the success method for consistency in logging style
            self.success(f"Logger started at {debug_level.upper()} level")

    def error(self, message: str):
        # Errors are shown in both PRODUCTION and TESTING levels
        if self._log_level >= LEVEL_PRODUCTION:
            print(f"{COLOR_RED}{message}.{COLOR_RESET}")

    def warning(self, message: str):
        # Warnings are shown in both PRODUCTION and TESTING levels
        if self._log_level >= LEVEL_PRODUCTION:
            print(f"{COLOR_YELLOW}{message}.{COLOR_RESET}")

    def info(self, message: str):
        # Info messages are only shown in TESTING level
        if self._log_level >= LEVEL_TESTING:
            print(f"{COLOR_BLUE}{message}.{COLOR_RESET}")

    def success(self, message: str):
        # Success messages are shown in both PRODUCTION and TESTING levels
        if self._log_level >= LEVEL_PRODUCTION:
            print(f"{COLOR_GREEN}{message}.{COLOR_RESET}")
