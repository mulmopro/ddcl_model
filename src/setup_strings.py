#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
TOTAL FLUX
'''
def singlephase_setup(domain_size=[260, 256], dx=0.0001, aperture=50e-6):

    code = f""" 
            import DPFEHM
            import Zygote
                
            ns   = {domain_size}
            mins = [0, 0]
            dx = {dx}
            dy = {dx}
            dz = {aperture}
            maxs = ns .* [dx, dy]
            periodic = [false, true]
            
            function getpoints(min, max, n)
                return range(min, max; length=n)
            end
            
            function regulargrid2d(mins, maxs, ns, dz; periodic=[false, true])
                linearindex = (i1, i2)->i2 + ns[2] * (i1 - 1)

                coords = Array{{Float64}}(undef, 2, prod(ns))
                xs = getpoints(mins[1], maxs[1], ns[1])
                ys = getpoints(mins[2], maxs[2], ns[2])

                dx = xs[2] - xs[1]
                dy = ys[2] - ys[1]

                j = 1
                neighbors = Array{{Pair{{Int, Int}}}}(
                    undef,
                    2 * prod(ns) - ns[1] - ns[2] +
                    ifelse(periodic[1], ns[2], 0) +
                    ifelse(periodic[2], ns[1], 0)
                )

                areasoverlengths = Array{{Float64}}(undef, length(neighbors))
                volumes = Array{{Float64}}(undef, 0)

                for i1 = 1:ns[1]
                    for i2 = 1:ns[2]
                        push!(volumes, dx * dy * dz)

                        coords[1, linearindex(i1, i2)] = xs[i1]
                        coords[2, linearindex(i1, i2)] = ys[i2]

                        if i1 < ns[1]
                            neighbors[j] = linearindex(i1, i2)=>linearindex(i1 + 1, i2)
                            areasoverlengths[j] = dy * dz / dx
                            j += 1
                        elseif i1 == ns[1] && periodic[1]
                            neighbors[j] = linearindex(i1, i2)=>linearindex(1, i2)
                            areasoverlengths[j] = dy * dz / dx
                            j += 1
                        end

                        if i2 < ns[2]
                            neighbors[j] = linearindex(i1, i2)=>linearindex(i1, i2 + 1)
                            areasoverlengths[j] = dx * dz / dy
                            j += 1
                        elseif i2 == ns[2] && periodic[2]
                            neighbors[j] = linearindex(i1, i2)=>linearindex(i1, 1)
                            areasoverlengths[j] = dx * dz / dy
                            j += 1
                        end
                    end
                end

                return coords, neighbors, areasoverlengths, volumes
            end
            
            coords, neighbors, areasoverlengths, _ =
                regulargrid2d(mins, maxs, ns, dz; periodic=periodic)

            # remove dz because input to getfluxes is now transmissivity T = rho*g*b^3/(12*mu)
            areasoverlengths_no_dz = areasoverlengths ./ dz
            
            Qs = zeros(size(coords, 2))

            cell_to_edge(vals) = 0.5 .* (
                vals[map(p -> p[1], neighbors)] .+
                vals[map(p -> p[2], neighbors)]
            )

            boundaryhead(x, y) = (x - maxs[1]) / (mins[1] - maxs[1]) + 1
            
            dirichletnodes = Int[]
            dirichleths = zeros(size(coords, 2))

            for i = 1:size(coords, 2)
                if coords[1, i] == mins[1] || coords[1, i] == maxs[1]
                    push!(dirichletnodes, i)
                    dirichleths[i] = boundaryhead(coords[1:2, i]...)
                end
            end
            
            function pressure_difference(p, neighbors)
                return [p[i] - p[j] for (i, j) in neighbors]
            end

            function getfluxes(Ts)
                T_neighbors = cell_to_edge(Ts)

                p = DPFEHM.groundwater_steadystate(
                    T_neighbors,
                    neighbors,
                    areasoverlengths_no_dz,
                    dirichletnodes,
                    dirichleths,
                    Qs
                )

                return p
            end
            """

    return code