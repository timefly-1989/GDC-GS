from worker import *
i=int(sys.argv[1])
c=plan['panel'][i]['case']
for m in plan['arms']:
    run(c,m,1)
