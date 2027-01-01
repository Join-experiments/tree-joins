-- Figure 1. STATS-CEB query 64, PostId bucket 42. Expected output: 24 rows.
SELECT a0.Id,a1.Id,a2.Id,a3.Id,a4.Id,a5.Id
FROM comments AS a0,postHistory AS a1,postLinks AS a2,posts AS a3,users AS a4,votes AS a5
WHERE a0.CreationDate<=TIMESTAMP '2014-09-11 18:45:09'
  AND a0.CreationDate>=TIMESTAMP '2010-07-20 06:26:28'
  AND a0.Score=0
  AND a1.PostHistoryTypeId=5
  AND a1.PostId=a0.PostId
  AND a2.PostId=a0.PostId
  AND a3.FavoriteCount<=2
  AND a3.FavoriteCount>=0
  AND a3.PostTypeId=1
  AND a3.Id=a0.PostId
  AND a4.CreationDate>=TIMESTAMP '2010-09-18 01:58:41'
  AND a4.DownVotes<=0
  AND a4.UpVotes>=0
  AND a4.Id=a0.UserId
  AND a5.UserId=a0.UserId
  AND (((CAST(a0.PostId AS HUGEINT)*2654435761) & 4294967295) >> 26) = 42;
