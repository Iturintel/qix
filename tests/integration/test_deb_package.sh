#!/usr/bin/env bash
set -e

echo "Verifying DEB packaging configuration statically..."

echo "Checking dependencies in CMakeLists.txt..."
if grep -q 'CPACK_DEBIAN_PACKAGE_DEPENDS.*python3.*python3-pip' CMakeLists.txt; then
    echo "✓ python3 and python3-pip dependencies found in CMakeLists.txt."
else
    echo "✗ ERROR: python3 or python3-pip missing from DEB dependencies in CMakeLists.txt."
    exit 1
fi

echo "Checking control scripts..."
if grep -q "ldconfig" scripts/deb/postinst; then
    echo "✓ ldconfig found in postinst."
else
    echo "✗ ERROR: ldconfig missing from postinst."
    exit 1
fi

if grep -q "ldconfig" scripts/deb/postrm; then
    echo "✓ ldconfig found in postrm."
else
    echo "✗ ERROR: ldconfig missing from postrm."
    exit 1
fi

if grep -q 'CPACK_DEBIAN_PACKAGE_CONTROL_EXTRA.*postrm' CMakeLists.txt; then
    echo "✓ postrm is included in CPACK_DEBIAN_PACKAGE_CONTROL_EXTRA."
else
    echo "✗ ERROR: postrm is not configured in CMakeLists.txt."
    exit 1
fi

echo "All DEB package checks passed successfully!"
exit 0
