_users = [
    {"user_id": "小李", "user_email": "xiaoli@example.com"}
]


def get_current_user():
    """返回当前登录的用户，用数组保存，以便后面模拟多个用户
    """
    return _users[0]