// Ground and height controls are L, R, L above, R above. The return maps
// metres on a flat wall to the original photograph's annotation coordinates.
export function wallProjection(points, width, height, top = 23) {
  if (![2, 4].includes(points.length) || !points.every(p =>
    p.length === 2 && p.every(Number.isFinite)) || !(width >= 4 && width <= 160))
    throw Error('Complete the wall marks and length.')
  const [[x0,y0],[x1,y1]] = points
  const dx = x1-x0, dy = y1-y0
  if (!(dx > 0) || Math.abs(dy) > dx*.42) throw Error('Mark a level run from left to right.')
  if (points.length === 2) {
    return {
      point: (x,h) => [x0 + dx*x/width, y0 + dy*x/width - dx*h/width],
      // A division can be placed anywhere on its vertical.
      along: x => (x-x0)/dx*width,
    }
  }
  const [[xl,yl],[xr,yr]] = points.slice(2)
  if (xl>=xr || yl>=y0 || yr>=y1 || !(height >= .5 && height <= top))
    throw Error('Place the upper pair over the ground marks. Check the height.')
  // Solve the two remaining projective coefficients from the fourth corner.
  const a=x1-xr, b=xl-xr, c=y1-yr, d=yl-yr
  const e=x0-x1+xr-xl, f=y0-y1+yr-yl
  const det=a*d-b*c
  if (Math.abs(det)<1e-8) throw Error('The height line cannot be projected.')
  const u=(e*d-b*f)/det, v=(a*f-e*c)/det
  const px=dx+u*x1, py=dy+u*y1, qx=xl-x0+v*xl, qy=yl-y0+v*yl
  if (Math.min(1+u,1+v*top/height,1+u+v*top/height)<.00001)
    throw Error('The wall crosses the horizon. Check both pairs of marks.')
  return {
    point(x,h) {
      const t=x/width, z=h/height, w=1+t*u+z*v
      return [(x0+px*t+qx*z)/w,(y0+py*t+qy*z)/w]
    },
    along(x,y=y0+(x-x0)*dy/dx) {
      const A=px-x*u, B=qx-x*v, C=py-y*u, D=qy-y*v
      return width*((x-x0)*D-(y-y0)*B)/(A*D-B*C)
    },
  }
}

export function bayPattern(text) {
  const values=text.trim().split(/[ ,]+/).map(Number)
  if(values[0]<2 || values.some(n=>!Number.isInteger(n) || n<1 || n>12)
      || values.length - Number(values.at(-1)===1)>5)
    throw Error('Count the upper windows on each floor, from the first up. Use 1 last for an attic.')
  return values
}

export function checkBays(rows, shared) {
  const result=rows.map(bayPattern)
  if(shared && (rows.length<2 || result[0].length<2 ||
      result.some(r=>r.length!==result[0].length || new Set(r).size!==1)))
    throw Error('Shared heights need two or more houses with the same storey count and vertically aligned bays.')
  return result
}
