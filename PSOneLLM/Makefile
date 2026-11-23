# Wrapper around CMake + PSn00bSDK.
#
#   make           configure (first time only) and build .exe + .bin/.cue
#   make clean     delete build/
#   make rebuild   clean + build
#
# SDK location defaults to ~/psn00bsdk. Override with:
#   make PSN00BSDK_PREFIX=/opt/psn00bsdk

ifeq ($(strip $(PSN00BSDK_LIBS)),)
PSN00BSDK_PREFIX ?= $(HOME)/psn00bsdk
export PSN00BSDK_LIBS := $(PSN00BSDK_PREFIX)/lib/libpsn00b
export PATH := $(PSN00BSDK_PREFIX)/bin:$(PATH)
endif

PROJECT   := psonellm
BUILD_DIR := build

.PHONY: all clean rebuild

all: $(BUILD_DIR)/build.ninja
	cmake --build $(BUILD_DIR)
	@echo "==> $(CURDIR)/$(BUILD_DIR)/$(PROJECT).cue"

$(BUILD_DIR)/build.ninja:
	cmake --preset default

clean:
	rm -rf $(BUILD_DIR)

rebuild: clean all
