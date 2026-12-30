def add_item(item, target=None):
    if target is None:
        target = []
    target.append(item)
    return target