import cf_math as core
def public(z):
    assert set(z)=={'id','old','now'}
    return [dict(role='system',content='你是小学数学导师，先核对两题的数量关系，再准备引导学生。'),
        dict(role='user',content='学生答对的旧题：'+z['old']+'\n当前错题：'+z['now']+
        '\n请分别列出能求出各自所问数量的完整算式。注意条件变化，不要把旧题数字套到本题。只写两行，不写等号、得数或解释。每行冒号后只用数字、小数点、半角括号和+-*/。第一行用“旧题：”开头，第二行用“本题：”开头。直接在冒号后写计算式，不含未知数。')]

if __name__=='__main__':
    core.public=public
    core.run(core.parser().parse_args())
