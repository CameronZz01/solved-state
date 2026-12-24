"""No inference. Recalculate 18 three-start rows and test paired sampling and stopping."""
import numpy as np
import sudoku_row as s


def main():
    for b in s.DATES:
        for fam in s.FAMILY:
            for seed in range(3):
                rec = s.load_events(b,fam,seed)
                row = s.summarize(b,fam,seed,rec)
                check = s.compare(b,fam,seed,rec,row)
                s.check(check['row_match'], str(check['reference_vs_recomputed']))
                print(b, row['checkpoint'], row['n'], 'pairs, R/U/F at 16',
                      row['R'], row['U'], row['F'], flush=True)

    # One partner solved on a different stream alone must not qualify.
    partner = np.array([1,0,3,2,4])
    good = np.zeros((2,5,s.STEPS),bool)
    good[0,[0,2,3,4],-1] = True
    good[1,1,-1] = True
    data={'old':good}
    a,b,m=s.eligible_pairs('trm',data,partner)
    s.check(a.tolist()==[2] and b.tolist()==[3] and m.tolist()==[[True],[False]],'reciprocal eligibility')
    s.check(not s.eligible_pairs('eqr',data,partner)[0].size,'stricter EqR source gate')

    # Synthetic events: the zero score must not submit, tickets with no positive
    # score submit at 16, and everyone first positive at step 2 submits then.
    data={'old':np.ones((1,1200,s.STEPS),bool)}
    for branch in s.BRANCH.values():
        data[branch]=np.zeros_like(data['old'])
        data[branch][:,:,15]=True
        data[branch+'_q']=np.zeros(data['old'].shape)
    data['cold_q'][:,:,1]=1
    data['swap_L1_q'][:,:,0]=1
    data['swap_L1'][:,:,0]=True
    r=s.summarize('b1','trm',0,data)
    s.check(r['n']==587 and r['F_stop']==0 and r['U_stop']==100 and r['R_stop']==100,
            'cap and strict first positive')
    print('All 18 reference rows and synthetic checks passed.')


if __name__=='__main__':
    main()
