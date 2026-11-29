#!/usr/bin/env bash
#
# libembedding - fetch_onnxruntime.sh
# Download a prebuilt ONNX Runtime and lay it out as
# <dest>/onnxruntime-<platform>-<version>/{include,lib}, the layout of the
# official release archives that ONNXRUNTIME_ROOT points at.
#
#   fetch_onnxruntime.sh <platform> <version> [<dest>]
#
#   <platform>  linux-x64 | linux-aarch64 | osx-arm64 | osx-x86_64 | win-x64
#   <dest>      parent directory, default: current directory
#
# Primary source: the NuGet package Microsoft.ML.OnnxRuntime. It carries the
# same headers and shared libraries as the release archives for linux-x64,
# linux-arm64, osx-arm64 and win-x64, but only the unversioned library name, so
# the script recreates the versioned names and SONAME links the archives ship.
# Fallback, and the only source for osx-x86_64 (no NuGet build): the GitHub
# release asset of microsoft/onnxruntime. That repository has answered 404
# since 2026-11-18 (still on 2026-11-29; the onnxruntime GitHub organisation
# only hosts execution providers and demos), and trying it first cost every
# CI job a minute of retries before the NuGet download.
#
# The root path is printed on the last line of stdout.
#
# Auteur: David Orel
# Version: 1.14.0
#
# SPDX-License-Identifier: MIT

set -euo pipefail

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
    echo "usage: $0 <platform> <version> [<dest>]" >&2
    exit 2
fi
plat="$1"
ver="$2"
dest="${3:-.}"
root="$dest/onnxruntime-$plat-$ver"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$dest"

# Zip archives (the Windows release asset and every .nupkg): GNU tar cannot
# read them and unzip is missing from some images, Python is on every runner.
# Each candidate must run: on Windows "python3" can be the Microsoft Store stub.
unzip_to() {
    local py
    for py in python3 python; do
        if "$py" -c 'import zipfile' > /dev/null 2>&1; then
            "$py" -m zipfile -e "$1" "$2"
            return
        fi
    done
    unzip -q -o "$1" -d "$2"
}

# curl --retry only covers timeouts and some HTTP codes: an HTTP/2 stream
# reset (curl exit 92) is not retried, and --retry-all-errors is missing from
# the curl of manylinux_2_28. Retry here, falling back to HTTP/1.1.
download() {
    local out="$1" url="$2" attempt
    for attempt in 1 2 3; do
        if [ "$attempt" = 1 ]; then
            curl -fsSL --retry 5 --retry-delay 5 -o "$out" "$url" && return 0
        else
            curl -fsSL --retry 5 --retry-delay 5 --http1.1 -o "$out" "$url" && return 0
        fi
        echo "WARNING: download attempt $attempt failed: $url" >&2
        [ "$attempt" = 3 ] || sleep $((attempt * 10))
    done
    return 1
}

fetch_github() {
    local ext=tgz
    [ "$plat" = win-x64 ] && ext=zip
    local url="https://github.com/microsoft/onnxruntime/releases/download/v$ver/onnxruntime-$plat-$ver.$ext"
    echo "ONNX Runtime $ver ($plat): GitHub $url" >&2
    download "$tmp/ort.$ext" "$url" || return 1
    if [ "$ext" = tgz ]; then
        tar xzf "$tmp/ort.$ext" -C "$dest"
    else
        unzip_to "$tmp/ort.$ext" "$dest"
    fi
    [ -d "$root/include" ] && [ -d "$root/lib" ]
}

fetch_nuget() {
    local rid
    case "$plat" in
        linux-x64)     rid=linux-x64 ;;
        linux-aarch64) rid=linux-arm64 ;;
        osx-arm64)     rid=osx-arm64 ;;
        win-x64)       rid=win-x64 ;;
        *) echo "NuGet has no ONNX Runtime build for $plat" >&2; return 1 ;;
    esac
    local url="https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$ver/microsoft.ml.onnxruntime.$ver.nupkg"
    echo "ONNX Runtime $ver ($plat): NuGet $url" >&2
    download "$tmp/ort.nupkg" "$url" || return 1
    mkdir -p "$tmp/nupkg"
    unzip_to "$tmp/ort.nupkg" "$tmp/nupkg"

    rm -rf "$root"
    mkdir -p "$root/lib"
    cp -R "$tmp/nupkg/build/native/include" "$root/include"
    cp "$tmp/nupkg/runtimes/$rid/native/"* "$root/lib/"
    cp "$tmp/nupkg/LICENSE" "$tmp/nupkg/ThirdPartyNotices.txt" "$root/"

    # Same file names as the release archives: the library carries its
    # versioned name, the SONAME / install name (.so.1, .1.dylib) and the
    # unversioned link name point at it.
    case "$plat" in
        linux-*)
            (cd "$root/lib" &&
                mv libonnxruntime.so "libonnxruntime.so.$ver" &&
                ln -s "libonnxruntime.so.$ver" libonnxruntime.so.1 &&
                ln -s libonnxruntime.so.1 libonnxruntime.so) ;;
        osx-*)
            (cd "$root/lib" &&
                mv libonnxruntime.dylib "libonnxruntime.$ver.dylib" &&
                ln -s "libonnxruntime.$ver.dylib" libonnxruntime.1.dylib &&
                ln -s "libonnxruntime.$ver.dylib" libonnxruntime.dylib) ;;
    esac
}

if ! fetch_nuget; then
    echo "WARNING: NuGet package unavailable, trying the GitHub release asset" >&2
    rm -rf "$root"
    fetch_github
fi

ls -la "$root/lib" >&2
echo "$root"
