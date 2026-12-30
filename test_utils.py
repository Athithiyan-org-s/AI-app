#!/usr/bin/env python3
import pytest
from utils import add_item

def test_add_item():
    # Test 1: Basic usage (should not modify the same list across calls)
    result1 = add_item(1)
    assert result1 == [1]
    
    result2 = add_item(2)  # Should NOT be [1, 2] due to bug
    assert result2 == [2]

def test_add_item_explicit():
    # Test 2: Explicit empty list (should work correctly)
    target = []
    result = add_item(3, target=target)
    assert result == [3]
    
    result = add_item(4, target=target)  # Should append to the same list
    assert result == [3, 4]

if __name__ == "__main__":
    pytest.main(["-v", "test_utils.py"])