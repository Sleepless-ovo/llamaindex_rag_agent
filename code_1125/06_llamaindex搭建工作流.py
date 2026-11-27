"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/25 15:45
@Desc    : 
@Version : 1.0
"""

from llama_index.core.workflow import Workflow,StartEvent,StopEvent,step,Context,Event

class MyStartEvent(StartEvent):  # 2 用法
    name:str
    math_score:float | int
    english_score:float | int
    chinese_score:float | int

class TotalScoreEvent(Event):  # 3 用法
    name:str
    total_score:float | int

#日志事件
class LogEvent(Event):  # 3 用法
    message:str

# 等级事件
class GradeEvent(Event):  # 2 用法
    name:str
    total_score:float | int
    grade:str

# 搭建工作流
class StudentScoreWorkflow(Workflow):
    # 步骤一、计算总成绩
    @step
    async def calculate_total_score(self,ctx:Context,event:MyStartEvent) -> TotalScoreEvent:
        total_score = event.math_score + event.english_score + event.chinese_score  #计算总成绩
        ctx.write_event_to_stream(LogEvent(message=f"['步骤一：计算总成绩'] {event.name} 总成绩为：{total_score}"))  #写日志
        return TotalScoreEvent(name=event.name,total_score=total_score)

    # 步骤二、评定等级
    @step
    async def evaluate_grade(self,ctx:Context,event:TotalScoreEvent) -> GradeEvent:
        if event.total_score>=270:
            grade="优秀"
        elif event.total_score>=240:
            grade="良好"
        elif event.total_score>=180:
            grade="及格"
        else:
            grade="不及格"
        ctx.write_event_to_stream(LogEvent(message=f"['步骤二：评定等级'] {event.name} 总成绩为：{event.total_score}, 等级为：{grade}"))  #写日志
        return GradeEvent(name=event.name,total_score=event.total_score,grade=grade)

    # 步骤三、生成学生成绩单
    @step
    async def generate_score_sheet(self,ctx:Context,event:GradeEvent) -> StopEvent:
        score_sheet = (
            f"=====学生成绩单=====\n"
            f"姓名: {event.name}\n"
            f"总成绩: {event.total_score}\n"
            f"等级: {event.grade}\n"
        )
        ctx.write_event_to_stream(LogEvent(message=f"['步骤三：生成学生成绩单'] {event.name} 学生成绩单为：{score_sheet}"))  #写日志
        return StopEvent(result=score_sheet)

async def main():
    my_workflow = StudentScoreWorkflow()
    name = input("请输入学生姓名：")
    math_score = float(input("请输入数学成绩："))
    english_score = float(input("请输入英语成绩："))
    chinese_score = float(input("请输入语文成绩："))
    handler = my_workflow.run(start_event=MyStartEvent(name=name,math_score=math_score,english_score=english_score,chinese_score=chinese_score))

    # 打印日志
    print("流程执行过程: ")
    async for event in handler.stream_events():
        if isinstance(event, LogEvent):
            print(event.message)

    result = await handler
    print("最终结果为：",result)

if __name__ == '__main__':
    import asyncio
    asyncio.run(main())
