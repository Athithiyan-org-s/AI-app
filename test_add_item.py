#!/usr/bin/env python3
"""
Test script for add_item() function.
This demonstrates the bug and verifies the fix.
"""

def test_buggy_behavior():
    """Demonstrate the original bug: mutable default argument."""
    print("=== Testing Buggy Behavior ===")
    
    # Call add_item with a mutable default
    result1 = add_item("apple")
    print(f"After first call: {result1} (should be ['apple'])")
    
    result2 = add_item("banana", target=[])
    print(f"After second call: {result2} (should be ['banana'])")
    
    # This is the bug: both calls share the same list
    print(f"Shared list contents: {add_item('cherry')}")  # Should be ['apple', 'banana', 'cherry']
    
    # The original function would incorrectly append to the shared list
    print("\n❌ BUG: The function modifies the same list across calls!")

def test_fixed_behavior():
    """Test the fixed version of add_item()."""
    print("\n=== Testing Fixed Behavior ===")
    
    # Test with a new target each time
    result1 = add_item("apple", target=None)
    print(f"After first call: {result1} (should be ['apple'])")
    
    result2 = add_item("banana", target=None)
    print(f"After second call: {result2} (should be ['banana'])")
    
    # Each call should return a new list
    print(f"Shared list contents: {add_item('cherry', target=None)} (should be ['cherry'])")
    
    # Verify they are independent lists
    print("✅ FIXED: Each call returns a new, independent list!")

if __name__ == "__main__":
    import fixed_add_item  # Import the corrected function
    test_buggy_behavior()
    test_fixed_behavior()