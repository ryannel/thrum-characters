"""One chronological series per source. Revisions never become merge steps."""


def sequence(rows,sheet):
    if any(row.get('sheet')!=sheet for row in rows):
        raise ValueError('Cannot mix captures')
    active=sorted((r for r in rows if not r.get('previous')),key=lambda r:r['stage'])
    last=[]
    for number,row in enumerate(active,1):
        used=row['used']
        if (row['stage']!=number or len(set(used))!=number or len(used)!=number or
            used[:-1]!=last or (number==1 and used!=['front'])):
            raise ValueError('Each stage must add exactly one new view')
        last=used
    return active


def upsert(rows,new):
    """Keep earlier stages, and compare the prior revision of the same step.
    A changed input invalidates its downstream merges until rebuilt.
    """
    series=sequence(rows,new['sheet'])
    index=new['stage']-1
    updated=series[:index]+[new]
    sequence(updated,new['sheet'])
    previous=None
    if index<len(series):
        prior=series[index]
        if prior['used']!=new['used']:
            raise ValueError('Cannot compare different sets of observations')
        if prior['key']==new['key']:
            return [new if not row.get('previous') and row['stage']==new['stage'] else row for row in rows]
        previous=dict(prior,previous=True,title='Previous attempt',
                      description='Earlier attempt with the same references. Select the numbered stage to return.')
    return updated[:-1]+([previous] if previous else [])+[new]

