from . import PORT,transport
if __name__=='__main__':
    remote,_=transport()
    remote.access('access01' if PORT==21647 else 'access02')
