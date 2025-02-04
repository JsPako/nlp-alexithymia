# Python program made for the Synoptic Project
# Created by Jakub Swiniarski 
# ID: 22544938

# Python logger with ANSI colour coding for the terminal outputs,
# This is a custom class that can be called using:
# .error for prompts displaying critical faults,
# .warning for prompts displaying warnings,
# .info for informational prompts,
# .success for prompts displaying expected behaviour. 
class logger():
    
    # Initialiser function that defines what prompts can be displayed,
    # TESTING for all prompts,
    # PRODUCTION for ERROR and SUCCESS only.
    def __init__(self, debug_level):
        self.DEBUG_LEVEL = debug_level.upper()

        if self.check_debug_level() != -1:
            print(f"\033[92mCode logger started at {self.DEBUG_LEVEL} priority.")
        else:
            print(f"\033[91mCode logger NOT STARTED. Debug level error.")

    def check_debug_level(self):
        match self.DEBUG_LEVEL:
            case "TESTING":
                return 1
            case "PRODUCTION":
                return 0
            case _:
                return -1

    def error(self, message):
        if self.check_debug_level() >= 0:
            print(f"\033[91m" + message)

    def warning(self, message):
        if self.check_debug_level() >= 1:
            print(f"\033[93m" + message) 

    def info(self, message):
        if self.check_debug_level() >= 1:
            print(f"\033[94m" + message)

    def success(self, message):
        if self.check_debug_level() >= 0:
            print(f"\033[92m" + message)
        
if __name__ == "__main__":
    log = logger("testing")