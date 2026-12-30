# Buggy function (for testing)
def add_item_buggy(item, target=[]):
    target.append(item)
    return target

# Fixed function (correct implementation)
def add_item_fixed(item, target=None):
    if target is None:
        target = []
    target.append(item)
    return target