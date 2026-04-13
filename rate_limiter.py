"""限流器，用于限制一个Session调用API的次数。
对于需要限制的API，我们实例化一个限流器，用于记录每次客户调用的时间戳。
如果在 time_window 允许的范围内，用户调用次数超过限制，那么阻止这次调用。
"""
from collections import deque
import time


class InMemoryRateLimiter:
    def __init__(self, time_window: int = 60, max_calls: int = 5):
        """初始化实例
            args:
                time_window:int 时间窗口的大小，单位是秒，默认60秒
                max_calls:int 时间窗口内允许的最大调用次数
        """
        self.user_call_queue = {}
        self.max_calls = max_calls
        self.time_window = time_window

    def _init_queue(self, user_id: str) -> deque:
        queue = self.user_call_queue.get(user_id, None)
        if queue is None:
            self.user_call_queue[user_id] = deque(maxlen=self.max_calls)
        return self.user_call_queue[user_id]


    def is_allowed(self, user_id: str) -> bool:
        """判断是否可以调用，如果可以调用，返回 True，并且把这次查询当作调用。
        所以调用方如果不打算调用，就不要使用此方法，不然会浪费机会。
        """
        call_queue = self._init_queue(user_id)

        if len(call_queue) == 0:
            call_queue.append(time.time())
            return True

        # 队列不为空，先清空已经超出时间窗口的调用
        while call_queue[0] + self.time_window < time.time():
            call_queue.popleft()
            if len(call_queue) == 0:
                break

        # 未达到最大长度
        if len(call_queue) < self.max_calls:
            call_queue.append(time.time())
            return True
        
        return False


    def get_remaining(self, user_id: str) -> int:
        """返回可用的调用次数"""
        call_queue = self._init_queue(user_id)
        calls_in_window = [(time.time() - call) < self.time_window
                           for call in call_queue]
        
        return self.max_calls - sum(calls_in_window)


    def get_reset_time(self, user_id: str) -> float:
        """返回最早可用时间"""
        call_queue = self._init_queue(user_id)
        if len(call_queue) == 0:
            return 0

        # 队列不为空，先清空已经超出时间窗口的调用
        while call_queue[0] + self.time_window < time.time():
            call_queue.popleft()

        if len(call_queue) < self.max_calls:
            return 0
        
        return self.time_window - (time.time() - call_queue[0])
    

limiter = InMemoryRateLimiter()
