# Python program made for the Synoptic Project
# Created by Jakub Swiniarski 
# ID: 22544938

# Python logger with ANSI colour coding for the terminal outputs,
# This is a custom class that can be called using:
# .error for prompts displaying critical faults,
# .warning for prompts displaying warnings,
# .info for informational prompts,
# .success for prompts displaying expected behaviour. 
class Logger():
    
    # Initialiser function that defines what prompts can be displayed,
    # TESTING for all prompts,
    # PRODUCTION for ERROR and SUCCESS only.
    def __init__(self, debug_level):
        self.DEBUG_LEVEL = self.check_debug_level(debug_level.upper())

        # Check if the logger was initialised correctly, exit if not.
        if self.DEBUG_LEVEL != -1:
            self.success(f"Code logger started at {debug_level.upper()} priority")
        else:
            print(f"\033[91mCode logger NOT STARTED. Debug level error.\033[0m")
            exit()

    # Function that checks what the debug level is set to,
    # Returns either a 1, or 0 corresponding to TESTING, or PRODUCTION,
    # Will return a -1 for anything else. (Validity Check)
    def check_debug_level(self, debug_level):
        match debug_level:
            case "TESTING":
                return 1
            case "PRODUCTION":
                return 0
            case _:
                return -1

    # The following functions print to console if the debug level is satisfied.
    def error(self, message):
        if self.DEBUG_LEVEL >= 0:
            print(f"\033[91m{message}.\033[0m")

    def warning(self, message):
        if self.DEBUG_LEVEL >= 0:
            print(f"\033[93m{message}.\033[0m") 

    def info(self, message):
        if self.DEBUG_LEVEL >= 1:
            print(f"\033[94m{message}.\033[0m")

    def success(self, message):
        if self.DEBUG_LEVEL >= 0:
            print(f"\033[92m{message}.\033[0m")
